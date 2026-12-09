# This code is part of Qiskit.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Cancel commuting CCX pairs or replace them with exact relative-phase RCCX pairs."""
from __future__ import annotations
from bisect import bisect_right
from collections import OrderedDict
from copy import copy
import numpy as np

from qiskit._accelerate import inverse_cancellation
from qiskit import QuantumCircuit
from qiskit.circuit import Gate, Instruction, ControlledGate, Barrier, Reset, Measure
from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary as sel
from qiskit.circuit import library as gates
from qiskit.circuit.library import CCXGate, RCCXGate
from qiskit.converters import circuit_to_dag
from qiskit.dagcircuit import DAGCircuit
from qiskit.exceptions import QiskitError
from qiskit.transpiler.basepasses import TransformationPass
from qiskit.transpiler.target import Target
from qiskit.transpiler.passes import BasisTranslator
from qiskit.circuit.library.standard_gates import get_standard_gate_name_mapping
from qiskit.transpiler.passes.synthesis.plugin import HighLevelSynthesisPluginManager
from qiskit.transpiler.passes.synthesis.high_level_synthesis import HLSConfig

_PAIR_WINDOW = 1024  # Bound the operations retained in one candidate gap.
_RECENT_CANDIDATES = 2  # Try the preceding pair after a nearer candidate fails.
_MAX_CONE_QUBITS = 12  # Bound exact Boolean tables to 4,096 basis states.
_SEARCH_WORK_PER_OP = 64  # Allow interleaved local cones while bounding total gap visits linearly.
_LOCAL_GAP_OPS = 16  # Cache short relabelled gaps; longer gaps use physical wires directly.
_CACHE_SIZE = 256  # Bound small call-local semantic and replacement caches.
_GAP_CACHE_SIZE = 4096  # Bound retained short-gap patterns during one circuit scan.
_DEFINITION_DEPTH = 6  # Bound recursive custom-definition inspection and expansion.
_INITIAL_SCAN_OPS = 4096  # Avoid a full optional fact scan for one CCX in a large circuit.
_CONFIG = {
    "window": _PAIR_WINDOW,
    "recent": _RECENT_CANDIDATES,
    "max_cone": _MAX_CONE_QUBITS,
    "search_work_per_op": _SEARCH_WORK_PER_OP,
}
_STANDARD_NAMES = frozenset(get_standard_gate_name_mapping())


def _h_pair_indices(gap, owned=()):
    """Find Hadamard pairs with no intervening operation on their qubit."""
    if any(
        type(op) not in _TYPES and type(op) not in _H_TYPES and isinstance(op, gates.HGate)
        for op, _, _ in gap
    ):
        return set()
    last = {}
    removed = set()
    for index, (op, qs, _) in enumerate(gap):
        if type(op) in _H_TYPES and op.name not in owned:
            previous = last.pop(qs[0], None)
            if previous is not None:
                removed.update((previous, index))
            else:
                last[qs[0]] = index
        else:
            for q in qs:
                last.pop(q, None)
    return removed


def _reduce_h_pairs(gap):
    """Cancel Hadamard pairs with no intervening operation on their qubit."""
    removed = _h_pair_indices(gap)
    return [g for i, g in enumerate(gap) if i not in removed]


_NONUNITARY = {
    "measure",
    "reset",
    "delay",
    "if_else",
    "while_loop",
    "for_loop",
    "switch_case",
    "store",
    "box",
    "break_loop",
    "continue_loop",
}
_CLASSES = tuple(
    getattr(gates, name)
    for name in (
        "IGate",
        "XGate",
        "YGate",
        "ZGate",
        "SGate",
        "SdgGate",
        "TGate",
        "TdgGate",
        "PhaseGate",
        "U1Gate",
        "RZGate",
        "CXGate",
        "CYGate",
        "CZGate",
        "CPhaseGate",
        "CU1Gate",
        "CCXGate",
        "CCZGate",
        "CSGate",
        "CSdgGate",
        "RZZGate",
        "SwapGate",
        "CSwapGate",
        "RCCXGate",
    )
)
_TYPES = set(_CLASSES) | {
    type(op) for op in get_standard_gate_name_mapping().values() if op.base_class in _CLASSES
}
_DIAGONAL_CLASSES = tuple(
    getattr(gates, name)
    for name in (
        "IGate",
        "ZGate",
        "SGate",
        "SdgGate",
        "TGate",
        "TdgGate",
        "PhaseGate",
        "U1Gate",
        "RZGate",
        "CZGate",
        "CPhaseGate",
        "CU1Gate",
        "CCZGate",
        "CSGate",
        "CSdgGate",
        "RZZGate",
    )
)
_PHASE_FREE_CLASSES = (
    gates.IGate,
    gates.XGate,
    gates.CXGate,
    gates.CCXGate,
    gates.SwapGate,
    gates.CSwapGate,
)
_H_TYPES = {gates.HGate, type(gates.HGate())}
_RESET_TYPES = {Reset, type(Reset())}
_MEASURE_TYPES = {Measure, type(Measure())}


def _trusted(op):
    """Accept concrete standard implementations, excluding custom subclasses."""
    return type(op) in _TYPES


def _diagonal(op):
    """Recognize trusted diagonal gates, including symbolic phase parameters."""
    return _trusted(op) and isinstance(op, _DIAGONAL_CLASSES)


def _key(op):
    """Return a numeric semantic cache key, or None at an unsupported boundary."""
    if not _trusted(op):
        return None
    try:
        return (
            type(op),
            op.name,
            op.num_qubits,
            getattr(op, "ctrl_state", None),
            tuple(float(p) for p in op.params),
        )
    except (QiskitError, TypeError, ValueError, OverflowError):
        return None


def _action(op, *, cache):
    """Return a catalogue gate's little-endian permutation and column phases."""
    key = _key(op)
    if key is None or op.is_parameterized():
        return None
    if key in cache:
        return cache[key]
    indices = np.arange(1 << op.num_qubits)
    perm = indices.copy()
    phase = np.ones(len(indices), dtype=complex)
    base = op.base_class
    if isinstance(op, ControlledGate):
        # Standard controlled implementations fix the target action independently
        # of mutable base_gate metadata. Open controls use the same activation rule.
        nc = 2 if isinstance(op, (CCXGate, gates.CCZGate)) else 1
        active = (indices & ((1 << nc) - 1)) == op.ctrl_state
        target = indices >> nc
        if isinstance(op, (gates.CXGate, gates.CCXGate, gates.CYGate)):
            perm[active] ^= 1 << nc
            if isinstance(op, gates.CYGate):
                phase[active] = np.where(target[active] == 0, 1j, -1j)
        elif isinstance(op, gates.CSwapGate):
            swap = active & ((target & 1) != (target >> 1 & 1))
            perm[swap] ^= 3 << nc
        else:
            selected = active & (target == 1)
            if isinstance(op, (gates.CZGate, gates.CCZGate)):
                phase[selected] = -1
            elif isinstance(op, gates.CSGate):
                phase[selected] = 1j
            elif isinstance(op, gates.CSdgGate):
                phase[selected] = -1j
            else:  # CPhaseGate and CU1Gate.
                phase[selected] = np.exp(1j * key[-1][0])
    elif base in (gates.XGate, gates.YGate):
        perm ^= 1
        if base is gates.YGate:
            phase[:] = (1j, -1j)
    elif base is gates.SwapGate:
        perm[:] = (0, 2, 1, 3)
    elif base is RCCXGate:
        perm[[3, 7]] = (7, 3)
        phase[[3, 5, 7]] = (1j, -1, -1j)
    elif base is gates.RZZGate:
        phase = np.exp(-0.5j * key[-1][0] * np.where((indices & 1) == (indices >> 1), 1, -1))
    elif base is gates.RZGate:
        phase = np.exp(-0.5j * key[-1][0] * np.array([1, -1]))
    elif base is not gates.IGate:
        fixed = {
            gates.ZGate: -1,
            gates.SGate: 1j,
            gates.SdgGate: -1j,
            gates.TGate: np.exp(0.25j * np.pi),
            gates.TdgGate: np.exp(-0.25j * np.pi),
        }
        phase[1] = fixed[base] if base in fixed else np.exp(1j * key[-1][0])
    res = (tuple(int(value) for value in perm), tuple(phase), bool(np.array_equal(perm, indices)))
    cache[key] = res
    return res


def _propagate(gap, wires, skip_diag, cap, *, action_cache):
    """Propagate an operator's support backwards through monomial gates.

    Disjoint gates commute with the propagated operator. Diagonal gates need not
    expand the support when propagating a diagonal operator with skip_diag.
    """
    support = set(wires)
    absorbed = []
    for op, qs, cs in reversed(gap):
        if support.isdisjoint(qs):
            continue
        if cs or op.name in _NONUNITARY or not _trusted(op):
            return None
        a = _action(op, cache=action_cache)
        phase_free = op.base_class in _PHASE_FREE_CLASSES or (
            _diagonal(op) and bool(op.params) and all(param == 0 for param in op.params)
        )
        if a is None:
            return None
        if not skip_diag and not phase_free:
            return None
        if a[2] and skip_diag:
            continue
        support.update(qs)
        absorbed.append((a, qs))
        if len(support) > cap:
            return None
    absorbed.reverse()
    return sorted(support), absorbed


def _compose_boolean(planes, idx, absorbed, mask, cache):
    """Compose local permutations on packed little-endian basis-state planes."""
    planes = planes.copy()
    # Bit j stores a qubit's value in basis state j; Boolean polynomials
    # update all basis states at once.
    for (perm, _, _), qs in absorbed:
        key = tuple(perm)
        cached = cache.get(key)
        if cached is None:
            terms = []
            for bit in range(len(qs)):
                coefficients = [int(value) >> bit & 1 for value in perm]
                for input_bit in range(len(qs)):
                    for value in range(len(perm)):
                        if value & (1 << input_bit):
                            coefficients[value] ^= coefficients[value ^ (1 << input_bit)]
                polynomial = tuple(
                    tuple(bit for bit in range(len(qs)) if i & (1 << bit))
                    for i, coefficient in enumerate(coefficients)
                    if coefficient
                )
                if polynomial != ((bit,),):
                    terms.append((bit, polynomial))
            if len(cache) < _CACHE_SIZE:
                cache[key] = terms
        else:
            terms = cached
        inputs = [planes[idx[q]] for q in qs]
        for output_bit, polynomial in terms:
            output = 0
            for term in polynomial:
                product = mask
                for input_bit in term:
                    product &= inputs[input_bit]
                output ^= product
            planes[idx[qs[output_bit]]] = output
    return planes


def _check_diagonal(support, absorbed, wires, *, simulation_cache=None):
    """Prove phase-diagonal invariance using exact exponents modulo four."""
    if simulation_cache is None:
        simulation_cache = {}
    mask = (1 << (1 << len(support))) - 1
    initial = [(mask // ((1 << (1 << j)) + 1)) << (1 << j) for j in range(len(support))]
    idx = {q: j for j, q in enumerate(support)}
    planes = _compose_boolean(initial, idx, absorbed, mask, simulation_cache)
    a, b, t = (idx[w] for w in wires)
    # The CCX/RCCX relative diagonal depends only on a&b and a&t.
    return (initial[a] & initial[b], initial[a] & initial[t]) == (
        planes[a] & planes[b],
        planes[a] & planes[t],
    )


def _ccx_correction(support, absorbed, wires, *, simulation_cache=None):
    """Prove a phase-free CCX sandwich equals its gap, optionally followed by CX."""
    if simulation_cache is None:
        simulation_cache = {}
    idx = {q: j for j, q in enumerate(support)}
    a, b, t = (idx[w] for w in wires)
    mask = (1 << (1 << len(support))) - 1
    initial = [(mask // ((1 << (1 << j)) + 1)) << (1 << j) for j in range(len(support))]
    width = 1 << len(support)
    flipped = initial.copy()
    flipped[t] ^= flipped[a] & flipped[b]
    inputs = [left | (right << width) for left, right in zip(initial, flipped)]
    outputs = _compose_boolean(inputs, idx, absorbed, mask | (mask << width), simulation_cache)
    gap_outputs = [value & mask for value in outputs]
    pair_outputs = [value >> width for value in outputs]
    pair_outputs[t] ^= pair_outputs[a] & pair_outputs[b]
    if gap_outputs == pair_outputs:
        return ()
    if any(gap_outputs[j] != pair_outputs[j] for j in range(len(support)) if j != t):
        return None
    difference = gap_outputs[t] ^ pair_outputs[t]
    for control in (a, b):
        if difference == gap_outputs[control]:
            return (support[control], wires[2])
    return None


def _gate_ok(op, qs, cs, wires, memo, *, action_cache):
    """Check whether one gap gate preserves the relative-phase diagonal."""
    if set(qs).isdisjoint(wires):
        return True
    if cs or not _trusted(op):
        return False
    if _diagonal(op):
        return True
    k = (_key(op), qs, cs, wires)
    if k not in memo:
        a = _action(op, cache=action_cache)
        support = sorted(set(wires).union(qs))
        memo[k] = a is not None and _check_diagonal(support, [(a, qs)], wires)
    return memo[k]


def _ccx_sig(item):
    """Identify a trusted closed-control CCX by its control set and target."""
    if item is None:
        return None
    op, qs, cs = item
    if _trusted(op) and isinstance(op, CCXGate) and (op.ctrl_state == 3) and (not cs):
        return (tuple(sorted(qs[:2])), qs[2])
    return None


def _controlled_base_matches(op):
    """Reject altered controlled-gate metadata before constructing a reset fold."""
    expected = {
        gates.CXGate: gates.XGate,
        gates.CCXGate: gates.XGate,
        gates.CYGate: gates.YGate,
        gates.CZGate: gates.ZGate,
        gates.CCZGate: gates.ZGate,
        gates.CSGate: gates.SGate,
        gates.CSdgGate: gates.SdgGate,
        gates.CPhaseGate: gates.PhaseGate,
        gates.CU1Gate: gates.U1Gate,
        gates.CSwapGate: gates.SwapGate,
    }
    base = op.base_gate
    nc = 2 if isinstance(op, (CCXGate, gates.CCZGate)) else 1
    return (
        op.num_ctrl_qubits == nc
        and _trusted(base)
        and base.base_class is expected.get(op.base_class)
        and base.params == op.params
    )


def _basis_supports(op, native, cache):
    """Check introduced gates against the declared basis and session rules."""
    if not native or op.name in native:
        return True
    key = _key(op)
    if key is None:
        return False
    if key not in cache:
        circuit = QuantumCircuit(op.num_qubits)
        circuit.append(op, range(op.num_qubits))
        try:
            BasisTranslator(sel, list(native)).run(circuit_to_dag(circuit))
        except QiskitError:
            cache[key] = False
        else:
            cache[key] = True
    return cache[key]


def _fold_constants(
    ops, actions, *, action_cache, native=(), owned=(), basis_cache=None, initial_zero=()
):
    """Fold numeric controlled gates using established computational-basis values."""
    if basis_cache is None:
        basis_cache = {}
    known = dict.fromkeys(initial_zero, 0)
    for k, item in enumerate(ops):
        if item is None:
            continue
        op, qs, cs = item
        name = op.name
        if isinstance(op, Barrier):
            known.clear()
            continue
        if type(op) in _RESET_TYPES:
            known[qs[0]] = 0
            continue
        if type(op) in _MEASURE_TYPES:
            continue
        if cs or name in _NONUNITARY or getattr(op, "blocks", ()) or (not _trusted(op)):
            for q in qs:
                known.pop(q, None)
            continue
        if all(q not in known for q in qs):
            continue
        if (
            _diagonal(op)
            and isinstance(op, ControlledGate)
            and (op.ctrl_state == (1 << op.num_ctrl_qubits) - 1)
        ):
            if any(known.get(q) == 0 for q in qs):
                new = ("delete",)
            else:
                rem = [q for q in qs if q not in known]
                if not rem:
                    continue
                base = op.base_gate
                new = ("sub", base.control(len(rem) - 1) if len(rem) > 1 else base, rem)
        elif isinstance(op, ControlledGate):
            nc = op.num_ctrl_qubits
            ctrl, tgt = (qs[:nc], qs[nc:])
            bits = [op.ctrl_state >> j & 1 for j in range(nc)]
            if any((q in known and known[q] != bits[j] for j, q in enumerate(ctrl))):
                new = ("delete",)
            elif any(q in known for q in ctrl):
                rem = [(q, bits[j]) for j, q in enumerate(ctrl) if q not in known]
                base = op.base_gate
                if rem:
                    state = sum((b << j for j, (q, b) in enumerate(rem)))
                    newop = base.control(len(rem), ctrl_state=state)
                else:
                    newop = base
                new = ("sub", newop, [q for q, _ in rem] + list(tgt))
            else:
                new = None
        else:
            new = None
        if op.name in owned or (
            isinstance(op, ControlledGate) and not _controlled_base_matches(op)
        ):
            new = None
        if (
            new is not None
            and new[0] != "delete"
            and (new[1].name in owned or not _basis_supports(new[1], native, basis_cache))
        ):
            new = None
        # Retain the numeric-only folding contract. Restricting a standard control
        # projector either disables it or removes a satisfied control. For the
        # recognized controlled diagonals, every zero input has unit phase.
        if new is not None and _key(op) is None:
            new = None
        if new is not None:
            actions[k] = new
            if new[0] == "delete":
                ops[k] = None
                continue
            op, qs = (new[1], tuple(new[2]))
            ops[k] = (op, qs, ())
            item = ops[k]
        a = _action(op, cache=action_cache) if all(q in known for q in qs) else None
        if a is not None:
            loc = sum((known[q] << j for j, q in enumerate(qs)))
            out = int(a[0][loc])
            for j, q in enumerate(qs):
                known[q] = out >> j & 1
            continue
        if isinstance(op, ControlledGate) and (not _diagonal(op)):
            nc = op.num_ctrl_qubits
            tgt = qs[nc:]
            ba = _action(op.base_gate, cache=action_cache)
            if ba is not None and ba[2]:
                continue
            for q in tgt:
                known.pop(q, None)
            continue
        a = _action(op, cache=action_cache)
        if a is not None and a[2]:
            continue
        for q in qs:
            known.pop(q, None)


def _gap_token(op, tokens):
    """Intern trusted semantics; custom operations receive distinct tokens."""
    hadamard = type(op) in _H_TYPES
    allowed = op.name not in _NONUNITARY and _trusted(op)
    semantic = (
        (
            type(op),
            op.name,
            op.num_qubits,
            op.num_clbits,
            getattr(op, "ctrl_state", None),
            tuple((type(p), repr(p)) for p in op.params),
        )
        if _trusted(op)
        else ("custom", len(tokens))
    )
    token = tokens.setdefault(semantic, len(tokens))
    return token, hadamard, allowed


def _canonical_gap(gap, wires, tokens):
    """Relabel a live gap exactly, rejecting blocked endpoint Hadamards."""
    mapping = {q: k for k, q in enumerate(wires)}
    pending = [False] * len(wires)
    arguments = {}
    key = []
    for op, qs, cs in gap:
        local = arguments.get(qs)
        if local is None:
            positions = tuple(mapping.setdefault(q, len(mapping)) for q in qs)
            endpoints = tuple(q for q in positions if q < len(wires))
            local = arguments[qs] = (positions, endpoints)
        positions, endpoints = local
        token, hadamard, allowed = _gap_token(op, tokens)
        hadamard = hadamard and len(qs) == 1
        if endpoints:
            if not hadamard and (cs or not allowed):
                return None
            if hadamard:
                pending[endpoints[0]] = not pending[endpoints[0]]
            elif any(pending[q] for q in endpoints):
                return None
        key.append((token, positions, cs))
    if any(pending):
        return None
    return tuple(key), tuple(mapping)


def _plan(ops, cfg):
    """Plan bounded rewrites with one preset configuration and call-local caches."""
    action_cache = {}
    actions = {}
    basis_cache = {}
    simulation_cache = {}
    gap_cache = OrderedDict()
    gap_tokens = {}
    initial_zero = cfg.get("initial_zero", ())
    if initial_zero:
        removed = _h_pair_indices(ops, cfg.get("owned", ()))
        for index in removed:
            actions[index] = ("delete",)
            ops[index] = None
    if initial_zero or any(item is not None and type(item[0]) in _RESET_TYPES for item in ops):
        _fold_constants(
            ops,
            actions,
            action_cache=action_cache,
            native=cfg.get("native", ()),
            owned=cfg.get("owned", ()),
            basis_cache=basis_cache,
            initial_zero=initial_zero,
        )
    blockers = {}
    for index, item in enumerate(ops):
        if item is None:
            continue
        op, qs, cs = item
        if (
            cs or op.name in _NONUNITARY or (not _trusted(op) and type(op) not in _H_TYPES)
        ) and _ccx_sig(item) is None:
            for q in qs:
                blockers.setdefault(q, []).append(index)
    work_left = cfg["search_work_per_op"] * len(ops)
    recent = {}
    used = set()
    memo = {}
    for j, item in enumerate(ops):
        if item is not None and isinstance(item[0], Barrier):
            recent.clear()
            continue
        sig = _ccx_sig(item)
        if sig is None or item[0].name in cfg.get("owned", ()):
            continue
        accepted = False
        for i in reversed(recent.get(sig, ())):
            if i in used or ops[i] is None or j - i - 1 > cfg["window"]:
                continue
            wires = sig[0] + (sig[1],)
            blocked = False
            for wire in wires:
                positions = blockers.get(wire, ())
                offset = bisect_right(positions, i)
                if offset < len(positions) and positions[offset] < j:
                    blocked = True
                    break
            if blocked:
                continue
            # Charge raw visits before allocating or reducing the gap. Cone width
            # separately bounds the cost of each exact Boolean proof.
            work = max(1, j - i - 1)
            if work > work_left:
                return actions
            work_left -= work
            gap = [g for g in ops[i + 1 : j] if g is not None]
            reduced = _reduce_h_pairs(gap)
            local_wires = wires
            local_reduced = reduced
            propagation = {}
            if len(reduced) <= _LOCAL_GAP_OPS:
                canonical = _canonical_gap(reduced, wires, gap_tokens)
                if canonical is None:
                    continue
                key, physical = canonical
                entry = gap_cache.get(key)
                if entry is None:
                    mapping = {q: k for k, q in enumerate(physical)}
                    local_reduced = [
                        (op, tuple(mapping[q] for q in qs), cs) for op, qs, cs in reduced
                    ]
                    entry = (local_reduced, {})
                    if len(gap_cache) >= _GAP_CACHE_SIZE:
                        gap_cache.popitem(last=False)
                    gap_cache[key] = entry
                local_reduced, propagation = entry
                local_wires = (0, 1, 2)
            if False not in propagation:
                propagation[False] = _propagate(
                    local_reduced,
                    local_wires,
                    skip_diag=False,
                    cap=cfg["max_cone"],
                    action_cache=action_cache,
                )
            res = propagation[False]
            if res is not None:
                correction = _ccx_correction(
                    res[0], res[1], local_wires, simulation_cache=simulation_cache
                )
                if correction is not None and (
                    not correction
                    or (
                        "cx" not in cfg.get("owned", ())
                        and _basis_supports(gates.CXGate(), cfg.get("native", ()), basis_cache)
                    )
                ):
                    actions[i] = ("delete",)
                    ops[i] = None
                    if correction:
                        control = wires[local_wires.index(correction[0])]
                        replacement = (control, sig[1])
                        actions[j] = ("sub", gates.CXGate(), list(replacement))
                        ops[j] = (gates.CXGate(), replacement, ())
                    else:
                        actions[j] = ("delete",)
                        ops[j] = None
                    used.update((i, j))
                    accepted = True
                    break
            if not cfg["relative_phase"]:
                continue
            native = cfg.get("native", ())
            if ops[i][0].name in native or ops[j][0].name in native:
                continue
            if not _basis_supports(RCCXGate(), native, basis_cache):
                continue
            diagonal_res = None
            propagated = False
            for controls in (sig[0], sig[0][::-1]):
                wires = controls + (sig[1],)
                proof_wires = (
                    local_wires
                    if controls == sig[0]
                    else (local_wires[1], local_wires[0], local_wires[2])
                )
                gate_pass = all(
                    _gate_ok(op, qs, cs, wires, memo, action_cache=action_cache)
                    for op, qs, cs in reduced
                )
                if not gate_pass:
                    # Swapping controls changes the phase polynomial, but
                    # not the propagated support or absorbed operations.
                    if not propagated:
                        if True not in propagation:
                            propagation[True] = _propagate(
                                local_reduced,
                                local_wires,
                                skip_diag=True,
                                cap=cfg["max_cone"],
                                action_cache=action_cache,
                            )
                        diagonal_res = propagation[True]
                        propagated = True
                    res = diagonal_res
                    if res is None or not _check_diagonal(
                        res[0], res[1], proof_wires, simulation_cache=simulation_cache
                    ):
                        continue
                actions[i] = ("sub", RCCXGate(), list(wires))
                actions[j] = ("sub", RCCXGate(), list(wires))
                ops[i] = (RCCXGate(), wires, ())
                ops[j] = (RCCXGate(), wires, ())
                used.update((i, j))
                accepted = True
                break
            if accepted:
                break
        if not accepted:
            recent.setdefault(sig, []).append(j)
            recent[sig] = recent[sig][-cfg["recent"] :]
    return actions


def _dag_ops(dag: DAGCircuit):
    """Record operations and wire indices without rebuilding circuit metadata."""
    nodes = list(dag.topological_op_nodes())
    qubits = {q: index for index, q in enumerate(dag.qubits)}
    clbits = {c: index for index, c in enumerate(dag.clbits)}
    ops = [
        (
            n.op,
            tuple(qubits[q] for q in n.qargs),
            tuple(clbits[c] for c in n.cargs),
        )
        for n in nodes
    ]
    return (nodes, ops)


def _apply_actions(dag, nodes, actions):
    """Apply planned deletions and replacements on the original endpoint wires."""
    replacements: dict[tuple[tuple | None, int, tuple[int, ...]], DAGCircuit] = {}
    for index, action in actions.items():
        node = nodes[index]
        if action[0] == "delete":
            dag.remove_op_node(node)
        else:
            qubits = [dag.find_bit(q).index for q in node.qargs]
            if action[2] == qubits:
                dag.substitute_node(node, action[1], inplace=True)
            else:
                positions = tuple(qubits.index(q) for q in action[2])
                key = (_key(action[1]), len(qubits), positions)
                subdag = replacements.get(key)
                if subdag is None:
                    replacement = QuantumCircuit(len(qubits))
                    replacement.append(action[1], positions)
                    subdag = circuit_to_dag(replacement)
                    if len(replacements) < _CACHE_SIZE:
                        replacements[key] = subdag
                dag.substitute_node_with_dag(node, subdag)
    return dag


def _materialized_definition(op, protected):
    """Inspect cached custom definitions without invoking lazy gate synthesis.

    Before layout, protect native operation names even if the Target supports
    them on only some qubits. A public definition override can differ from the
    cached template, so it cannot be substituted directly.
    """
    if (
        not isinstance(op, Gate)
        or isinstance(op, ControlledGate)
        or op.name in protected
        or op.name in _STANDARD_NAMES
        or getattr(op, "base_class", type(op)).__module__.startswith("qiskit.circuit.library.")
        or sel.has_entry(op)
        or type(op).definition is not Instruction.definition
    ):
        return None
    definition = getattr(op, "_definition", None)
    if not isinstance(definition, QuantumCircuit) or definition.num_clbits:
        return None
    return definition


def _may_have_work(dag, counts, *, initial_zero=False):
    """Require a trusted Toffoli candidate before reset or pair work."""
    candidates = dag.op_nodes(op=CCXGate)
    if not candidates:
        return False
    if counts.get("reset", 0):
        return True
    if initial_zero and (len(candidates) > 1 or sum(counts.values()) <= _INITIAL_SCAN_OPS):
        return True
    seen = set()
    for node in candidates:
        sig = _ccx_sig((node.op, tuple(dag.find_bit(q).index for q in node.qargs), node.cargs))
        if sig is not None:
            if sig in seen:
                return True
            seen.add(sig)
    return False


def _hides_ccx(op, protected, depth=0, cache=None, index=()):
    """Cache bounded searches by DAG node id and nested instruction indices."""
    if depth > _DEFINITION_DEPTH:
        return False
    definition = _materialized_definition(op, protected)
    if definition is None:
        return False
    if cache is None:
        cache = {}
    key = index
    if key in cache:
        return cache[key]
    found = 0
    for position, item in enumerate(definition.data):
        found += (
            1
            if _ccx_sig((item.operation, tuple(range(item.operation.num_qubits)), ())) is not None
            else _hides_ccx(item.operation, protected, depth + 1, cache, index + (position,))
        )
        if found >= 2:
            found = 2
            break
    cache[key] = found
    return found


def _expand_hidden(dag, protected, limit=_DEFINITION_DEPTH):
    """Expand eligible custom CCX definitions within a bounded number of rounds."""
    for _ in range(limit):
        cache = {}
        names = set(dag.count_ops()) - _STANDARD_NAMES - _NONUNITARY - {"barrier"} - protected
        if not names:
            return
        hits = [
            node
            for node in dag.named_nodes(*names)
            if _hides_ccx(node.op, protected, cache=cache, index=(node._node_id,))
        ]
        if not hits:
            return
        for node in hits:
            definition = _materialized_definition(node.op, protected)
            if any(item.clbits or item.operation.name in _NONUNITARY for item in definition.data):
                continue
            dag.substitute_node_with_dag(node, circuit_to_dag(definition))


def _cancel_runs(dag):
    """Cancel exact native inverses independently of the Boolean-search budget."""
    inverse_cancellation.run_inverse_cancellation_standard_gates(dag)
    return dag


class OptimizeToffoliPairs(TransformationPass):
    """Optimize closed-control Toffoli pairs in the default init stage at levels 2 and 3.

    Relative-phase replacement requires a nonempty supported basis without native
    CCX support, whether supplied as a Target or basis_gates. Exact pair cancellation
    and reset-established simplifications remain available without a basis.

    A phase-free gap can also reduce a pair to one CX when exact Boolean checks
    prove that only the target differs, by one output control value.

    Initial-zero folding requires both ``initial_zero=True`` and
    ``qubits_initially_zero=True``. It preserves the output state from zero,
    including global phase, but can change the circuit unitary. Presets enable
    it only with ``PassManagerConfig.enable_toffoli_initial_zero=True``.
    Reset and initial-zero folding both require a CCX candidate.
    A lone CCX in a circuit larger than 4,096 operations skips this optional scan.

    Every eligible circuit receives one exact native cancellation round before
    pair search, unless synthesis configuration or plugins own the operations.
    Pair search charges raw gap lengths against 64 positions per input operation; the
    ordinary preset synthesis and inverse-cancellation passes always run afterward.
    Search exhaustion only declines further pair rewrites.

    Barriers delimit pair search and reset-established values in DAGCircuit
    topological order. A disjoint barrier's source position does not order the
    pair's qubits. Control-flow bodies are not traversed, and bounded rewrites
    need not reach a fixed point.

    Cached custom definitions can expose pairs when a basis is specified. Expansion
    is retained only if a rewrite is accepted. Library, controlled, native,
    session-equivalent and synthesis-managed gates stay opaque. Lazy definitions
    are not built. Introduced gates must translate to the requested basis.

    Search considers two recent candidates within 1,024 operations, with at most
    12 qubits in each propagated cone and six definition-expansion rounds. Exact
    Boolean checks preserve global phase and can take exponential space in the
    cone size. Custom init stage plugins bypass this private pass.
    """

    def __init__(
        self,
        target: Target | None = None,
        basis_gates: list[str] | None = None,
        hls_config: HLSConfig | None = None,
        *,
        relative_phase: bool = True,
        qubits_initially_zero: bool = False,
        initial_zero: bool = False,
    ):
        """Configure the bounded optimization and preserve synthesis ownership.

        Args:
            target: Target whose operation names take precedence over ``basis_gates``.
            basis_gates: Supported operation names when ``target`` is not supplied.
            hls_config: Synthesis configuration for protected operations.
            relative_phase: Whether to allow RCCX pairs when the target supports translation.
            qubits_initially_zero: Whether the input qubits are assumed to start in zero.
            initial_zero: Explicitly enable state-only folding from initial zero values.
        """
        super().__init__()
        native = set(target.operation_names) if target is not None else set(basis_gates or ())
        self.cfg = dict(
            _CONFIG,
            relative_phase=relative_phase and bool(native) and "ccx" not in native,
            native=native,
        )
        self._native = native
        self._hls_config = hls_config
        self._initial_zero = initial_zero and qubits_initially_zero

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        """Apply rewrites under the configured input-state contract.

        Args:
            dag: Circuit to optimize.

        Returns:
            DAGCircuit: Optimized DAG. Accepted rewrites may mutate the input DAG.
        """
        original = dag
        counts = dag.count_ops()
        custom_names = set(counts) - _STANDARD_NAMES - _NONUNITARY - {"barrier"} - self._native
        minimum = 1 if self._initial_zero or counts.get("reset", 0) else 2
        candidates = counts.get("ccx", 0)
        if candidates < minimum:
            candidates = len(dag.op_nodes(op=CCXGate))
        if candidates < minimum:
            if self._native and custom_names:
                cache: dict[tuple[int, ...], int] = {}
                for node in dag.named_nodes(*custom_names):
                    candidates += _hides_ccx(
                        node.op, self._native, cache=cache, index=(node._node_id,)
                    )
                    if candidates >= minimum:
                        break
            if candidates < minimum:
                return original
        protected = None
        if (
            self._native
            and custom_names
            and any(
                _materialized_definition(node.op, self._native) is not None
                for node in dag.named_nodes(*custom_names)
            )
        ):
            protected = self._native | set(HighLevelSynthesisPluginManager().op_names())
            if self._hls_config is not None:
                protected.update(self._hls_config.methods)
            dag = copy(dag)
            _expand_hidden(dag, protected)
            counts = dag.count_ops()
        if not _may_have_work(dag, counts, initial_zero=self._initial_zero):
            return original
        if protected is None:
            protected = self._native | set(HighLevelSynthesisPluginManager().op_names())
            if self._hls_config is not None:
                protected.update(self._hls_config.methods)
        before = sum(counts.values())
        # Respect explicit synthesis ownership; the ordinary pipeline still performs
        # its own inverse cancellation after synthesis in either case.
        if self._hls_config is None and not (protected - self._native).intersection(counts):
            _cancel_runs(dag)
        cancelled = sum(dag.count_ops().values()) < before
        nodes, ops = _dag_ops(dag)
        actions = _plan(
            ops,
            dict(
                self.cfg,
                owned=protected - self._native,
                initial_zero=range(dag.num_qubits()) if self._initial_zero else (),
            ),
        )
        if not actions:
            return dag if cancelled else original
        return _apply_actions(dag, nodes, actions)
