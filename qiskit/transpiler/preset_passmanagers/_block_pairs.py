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

"""Resynthesize pairs of two-qubit blocks separated by gates on other qubit pairs."""

from __future__ import annotations

import copy
from collections import defaultdict, deque
from itertools import chain
from math import atan2, cos, fsum, sin

import numpy as np

from qiskit._accelerate.two_qubit_decompose import two_qubit_local_invariants
from qiskit._accelerate.unitary_synthesis import synthesize_unitary_matrix
from qiskit.circuit.library import UnitaryGate
from qiskit.dagcircuit import DAGCircuit
from qiskit.synthesis.two_qubit.two_qubit_decompose import two_qubit_cnot_decompose
from qiskit.transpiler.basepasses import TransformationPass
from qiskit.transpiler.coupling import CouplingMap
from qiskit.transpiler.passes import ConsolidateBlocks, Optimize1qGatesDecomposition
from qiskit.transpiler.target import Target

# Conjugation must keep a Pauli axis on its qubit within this Frobenius-norm tolerance.
# Keep it near round-off to limit the error accumulated while moving through gap blocks.
_COMMUTE_ATOL = 1e-12
# A safety bound on adversarial inputs, in gap blocks per qubit; not tuned.
_MAX_GAP = 400
# Each of these gates equals CX up to single-qubit gates, so CX count is the common cost.
_CX_EQUIVALENT = frozenset({"cx", "cz", "ecr"})
# Maximum entrywise error before trusting a synthesis's CX count. The 1e-10 threshold allows
# round-off while rejecting the inexact syntheses in https://github.com/Qiskit/qiskit/issues/17443.
_SYNTHESIS_ATOL = 1e-10
# A conservative tolerance for _bound, above _SYNTHESIS_ATOL to allow invariant sensitivity.
# Lower bounds only prune candidates; the synthesis check still verifies every accepted rewrite.
_INVARIANT_ATOL = 1e-6
# Use the standard CX decomposer for counts and for checking that its synthesis is accurate.
_DECOMPOSER = two_qubit_cnot_decompose
# Identities for a single qubit and a two-qubit block, whose matrices have dimensions 2 and 4.
_I2, _I4 = np.eye(2, dtype=complex), np.eye(4, dtype=complex)
# Exchange the qubits of a 4x4 matrix with _SWAP @ matrix @ _SWAP.
_SWAP = _I4[[0, 2, 1, 3]]
# I, X, Y, Z form the operator basis used to resolve same-qubit and other-qubit components.
_PAULIS = np.array([_I2, [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
# For each qubit of a block (qubit 0 is the lower-numbered circuit qubit), as flattened 4x4
# matrices: _OWN holds X, Y and Z on that qubit, and _BOTH the twelve Pauli products that act
# non-trivially on the other qubit. These separate the preserved axis from off-qubit terms.
_OWN = np.array(
    [[np.kron(_I2, p).ravel() for p in _PAULIS[1:]], [np.kron(p, _I2).ravel() for p in _PAULIS[1:]]]
)
_BOTH = np.array(
    [
        [np.kron(q, p).ravel() for q in _PAULIS[1:] for p in _PAULIS],
        [np.kron(p, q).ravel() for q in _PAULIS[1:] for p in _PAULIS],
    ]
)
# Three orthonormal Pauli axes initialize an unconstrained qubit. The shared array is read-only
# so one pass invocation cannot alter another's initial axes.
_EYE3 = np.eye(3)
_EYE3.setflags(write=False)
# Before any gap block, the start and current axes coincide. The empty key marks this initial
# state in the cache; subsequent keys contain both axis arrays' bytes, one axis per column.
_FREE = (b"", _EYE3, _EYE3)


def _axis_maps(matrices):
    """Describe how conjugation by each 4x4 unitary maps each qubit's Pauli axes.

    A Pauli axis is a real unit vector ``n`` representing ``n . (X, Y, Z)`` on one qubit.
    Return four arrays indexed by (matrix, qubit):

    * ``count``: the number of independent axes kept on the same qubit within the
      classification tolerance (0, 1 or 3); :func:`_step` also checks their combined error;
    * ``axis``: the preserved axis when ``count`` is 1;
    * ``leak``: ``norm(leak @ n)`` is the Frobenius norm of the mapped operator's part
      acting on the other qubit;
    * ``image``: ``image @ n`` is the mapped operator's part on the same qubit.
    """
    adjoints = matrices.conj().swapaxes(-1, -2)[:, None, None]
    moved = matrices[:, None, None] @ _OWN.reshape(2, 3, 4, 4) @ adjoints
    # (matrix, qubit, Pauli axis, flattened 4x4 operator)
    moved = moved.reshape(-1, 2, 3, 16)
    # Pauli-basis coefficients are real because the conjugated operators are Hermitian.
    # trace(P @ P) = 4, so / 4 gives coefficients; / 2 scales them to Frobenius norm,
    # since a two-qubit Pauli has norm 2.
    image = (moved @ _OWN.conj().swapaxes(-1, -2)).real.swapaxes(-1, -2) / 4
    spread = (moved @ _BOTH.conj().swapaxes(-1, -2)).real.swapaxes(-1, -2) / 2
    _, values, right = np.linalg.svd(spread, full_matrices=False)
    count = np.count_nonzero(values <= _COMMUTE_ATOL, axis=-1)
    # If two axes stay on the qubit, their product gives the third. Exactly two zero singular
    # values can only be round-off; conservatively treat the block as preserving none.
    count = np.where(count == 2, 0, count)
    # Singular values are descending, so the last right-singular vector is the preserved axis.
    return count, right[..., 2, :], values[..., None] * right, image


def _step(state, count, axis, leak, image):
    """Advance a qubit's tracked axes through one gap block, or return None if no axis
    survives the same-qubit and unit-norm error checks.
    """
    _, start, current = state
    # Three columns mean the qubit is still unconstrained.
    if current.shape[1] == 3 and count != 3:
        if count == 0:
            return None
        # The block preserves one axis only. Express it in the axes at the start of the gap.
        pick = current.T @ axis
        pick /= np.linalg.norm(pick)
        start, current = start @ pick[:, None], current @ pick[:, None]
    moved = image @ current
    norms = np.linalg.norm(moved, axis=0)
    # Bound both the discarded off-qubit part and the deviation from a unit axis.
    # The factor 2 converts the latter to Frobenius norm for a Pauli on two qubits.
    if np.linalg.norm(leak @ current) + 2 * np.linalg.norm(norms - 1) > _COMMUTE_ATOL:
        return None
    current = moved / norms
    return start.tobytes() + current.tobytes(), start, current


def _bound(matrix) -> int:
    """A lower bound on the CX count of a synthesis within ``_SYNTHESIS_ATOL`` of ``matrix``.

    With the local invariants ``G1`` and ``G2``, fewer than three CX gates need ``G1`` real and
    nonnegative; one CX gate has ``(G1, G2) = (0, 1)`` and none has ``(1, 3)``.
    The comparisons use ``_INVARIANT_ATOL`` so this bound only prunes candidates;
    an accepted rewrite still requires an entrywise synthesis check.
    """
    real, imaginary, second = two_qubit_local_invariants(matrix)
    if abs(imaginary) > _INVARIANT_ATOL or real < -_INVARIANT_ATOL:
        return 3
    if abs(real - 1) <= _INVARIANT_ATOL and abs(second - 3) <= _INVARIANT_ATOL:
        return 0
    if abs(real) <= _INVARIANT_ATOL and abs(second - 1) <= _INVARIANT_ATOL:
        return 1
    return 2


class _Block:
    """A two-qubit gate run represented by one matrix.

    Attributes:
        wires: The two circuit qubit indices, with the lower index as matrix qubit 0.
        at: The block's position in the sequence on each qubit.
        matrix: The 4x4 unitary of the block.
        key: Matrix bytes used as a cache key.
        nodes: The original circuit nodes, once matched to a collected run.
        before: The preceding block on the same pair, if its gap is within ``_MAX_GAP``.
        after: The following block on the same pair, if its gap is within ``_MAX_GAP``.
        cost: The CX count, once computed; None until then.
        changed: Whether a rewrite replaced the matrix and must be applied to the circuit.
    """

    __slots__ = ("after", "at", "before", "changed", "cost", "key", "matrix", "nodes", "wires")

    def __init__(self, wires, at, matrix):
        self.wires, self.at, self.matrix, self.key = wires, at, matrix, matrix.tobytes()
        self.nodes = self.cost = self.before = self.after = None
        self.changed = False


class _ResynthesizeBlockPairs(TransformationPass):
    """Resynthesize pairs of two-qubit blocks separated by gates on other qubit pairs.

    A block is a gate run represented by a 4x4 matrix. Take two blocks ``B`` and ``P`` on
    the same qubits, with other blocks between them (the gap). For single-qubit Pauli axes
    ``u`` and ``v`` on distinct qubits, ``G = (I + u + v - u v) / 2`` is self-inverse and
    locally equivalent to CX. Insert ``G; G`` after ``B`` and merge the first copy into ``B``.
    Move the second through the gap: each gap block must map its shared-qubit Pauli axis to
    a Pauli axis on the same qubit within ``_COMMUTE_ATOL``. It arrives as another such gate
    ``G'``, which is merged into ``P``::

        B; gap; P    ==    (B; G); gap; (G'; P)

    A qubit starts unconstrained, with X, Y and Z as candidate axes. A gap block that preserves
    only one axis determines the starting axis, which need not be X, Y or Z. A block preserving
    none, or an operation that is not a supported block, ends the search.

    Apply the rewrite when the two merged blocks need fewer CX gates. Counts come from
    :class:`.TwoQubitBasisDecomposer`; syntheses of both original and both candidate matrices
    must reproduce them within ``_SYNTHESIS_ATOL``, since a reported count can be too low
    (https://github.com/Qiskit/qiskit/issues/17443). The first lowest-count improvement wins;
    :func:`_bound` skips candidates that cannot lower the count.

    The circuit must be physical and its two-qubit basis gates should be ``cx``, ``cz`` or
    ``ecr``. Collect blocks once with :meth:`.DAGCircuit.collect_2q_runs` and
    :class:`.ConsolidateBlocks` on a copy, recovering removed runs from their original
    gates and positions. Only the top-level circuit is considered; control
    flow, measurements, barriers and unsupported operations end a gap. A rewrite retries
    pairs with a changed block at an endpoint or inside their gap. Each rewrite lowers the
    total CX count, so the search terminates.

    Changed blocks use the configured ``approximation_degree`` as in :class:`.UnitarySynthesis`,
    followed by :class:`.Optimize1qGatesDecomposition` on the whole circuit. Without a target
    or basis gates, changed blocks remain :class:`.UnitaryGate` instructions. A circuit with
    no rewrite is returned unchanged.
    """

    def __init__(
        self,
        target: Target | None = None,
        basis_gates: list[str] | None = None,
        coupling_map: CouplingMap | None = None,
        approximation_degree: float | None = 1.0,
    ):
        """Initialize the pass.

        Args:
            target: the target of the circuit. Costs are CX counts, so its two-qubit gates
                should be ``cx``, ``cz`` or ``ecr``.
            basis_gates: the basis gates, used without a target.
            coupling_map: the coupling map, used without a target.
            approximation_degree: the approximation degree of the synthesis of changed blocks.
        """
        super().__init__()
        # Matrix-keyed caches hold axis maps, tracked axes, rewrites and syntheses.
        # Results are reusable across circuits, but run() clears them to bound retained memory.
        self._maps_of, self._step_of, self._rewrite_of, self._synthesis_of = {}, {}, {}, {}
        self._synthesis = self._optimize_1q = self._sequences = self._degree = None
        if target is not None or basis_gates:
            edges = set(coupling_map.get_edges()) if coupling_map is not None else set()
            self._synthesis = (target, set(basis_gates or ()), edges, approximation_degree)
            self._optimize_1q = Optimize1qGatesDecomposition(basis=basis_gates, target=target)

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        """Rewrite the pairs of ``dag`` that improve and return the resulting DAG."""
        blocks, self._sequences = _collect_units(dag)
        self._classify(unit for line in self._sequences for unit in line if unit is not None)
        last = {}
        for block in blocks:
            earlier, last[block.wires] = last.get(block.wires), block
            if earlier is not None and all(
                stop - start <= _MAX_GAP + 1 for start, stop in zip(earlier.at, block.at)
            ):
                earlier.after, block.before = block, earlier
        # Count distinct qubit pairs on each qubit so _spanning can stop once all are seen.
        self._degree = [
            len({unit.wires for unit in line if unit is not None}) for line in self._sequences
        ]
        queue = deque(block for block in blocks if block.after is not None)
        queued = set(queue)
        while queue:
            block = queue.popleft()
            queued.discard(block)
            partner, rewrote = block.after, False
            while self._improve(block, partner):
                rewrote = True
            if rewrote:
                again = (block.before, partner, *self._spanning(block), *self._spanning(partner))
                for other in again:
                    if other is not None and other.after is not None and other not in queued:
                        queue.append(other)
                        queued.add(other)
        # Release circuit nodes and stored syntheses after the search.
        for cache in (self._maps_of, self._step_of, self._rewrite_of, self._synthesis_of):
            cache.clear()
        self._sequences = self._degree = None
        if _write_back(dag, [block for block in blocks if block.changed], self._synthesis):
            dag = self._optimize_1q.run(dag)
        return dag

    def _classify(self, blocks):
        """Store the axis maps of the block matrices that have none yet, in one batch."""
        new = {block.key: block.matrix for block in blocks if block.key not in self._maps_of}
        if new:
            maps = _axis_maps(np.array(list(new.values())))
            for index, key in enumerate(new):
                self._maps_of[key] = [[part[index, qubit] for part in maps] for qubit in (0, 1)]

    def _spanning(self, unit):
        """Yield the first block of every pair whose gap contains ``unit``.

        On each qubit of ``unit``, find the nearest earlier block of each other qubit pair.
        """
        for wire, position in zip(unit.wires, unit.at):
            line, seen = self._sequences[wire], {unit.wires}
            for index in range(position - 1, max(position - 1 - _MAX_GAP, -1), -1):
                other = line[index]
                if other is None or len(seen) == self._degree[wire]:
                    break
                if other.wires not in seen:
                    seen.add(other.wires)
                    yield other

    def _improve(self, block, partner) -> bool:
        """Apply the lowest-CX-count verified rewrite; return False when none improves the pair."""
        states = []
        for wire, start, stop in zip(block.wires, block.at, partner.at):
            state = _FREE
            for unit in self._sequences[wire][start + 1 : stop]:
                if unit is None:
                    return False
                key = (state[0], unit.key, qubit := int(unit.wires[1] == wire))
                if key not in self._step_of:
                    self._step_of[key] = _step(state, *self._maps_of[unit.key][qubit])
                state = self._step_of[key]
                if state is None:
                    return False
            states.append(state)
        key = (block.key, partner.key, states[0][0], states[1][0])
        if key not in self._rewrite_of:
            self._rewrite_of[key] = self._cheapest(block, partner, states)
        if self._rewrite_of[key] is None:
            return False
        for unit, (matrix, unit_key, cost) in zip((block, partner), self._rewrite_of[key]):
            unit.matrix, unit.key, unit.cost, unit.changed = matrix, unit_key, cost, True
        # Retried pairs can contain either changed block in their gap; classify both in one batch.
        self._classify((block, partner))
        return True

    def _cheapest(self, block, partner, states):
        """Return the first lowest-CX-count verified improvement as (matrix, key, cost)
        per block, or None if no candidate improves the pair.
        """
        sides = []
        for qubit, (_, start, current) in enumerate(states):
            # Express start and end axes as operators for constructing CX-equivalent gates.
            ends = np.stack((start.T, current.T), axis=1)
            sides.append((ends @ _OWN[qubit]).reshape(-1, 2, 4, 4))
        # G = (I + u + v - u v) / 2 is self-inverse for Pauli axes on distinct qubits.
        # Try each axis pair, with the lower-numbered qubit's axis in the outer loop.
        a, b = sides[0][:, None], sides[1][None, :]
        helpers = ((_I4 + a + b - a @ b) / 2).reshape(-1, 2, 4, 4)
        # G follows the first block; the gate G' moved through the gap precedes the second.
        matrices = list(zip(helpers[:, 0] @ block.matrix, partner.matrix @ helpers[:, 1]))
        bounds = [_bound(first) + _bound(second) for first, second in matrices]
        units = (block, partner)
        # Any two-qubit unitary needs at most three CX gates, even before synthesis.
        if min(bounds) >= sum(3 if unit.cost is None else unit.cost for unit in units):
            return None
        for unit in units:
            if unit.cost is None:
                # A lower bound of three is exact because no synthesis needs more CX gates.
                bound = _bound(unit.matrix)
                unit.cost = bound if bound == 3 else self._cost(unit.key, unit.matrix)
        cost = block.cost + partner.cost
        candidates = []
        for pair, bound in zip(matrices, bounds):
            if bound < cost:
                keys = [matrix.tobytes() for matrix in pair]
                candidates.append((list(map(self._cost, keys, pair)), keys, pair))
        # Lowest total first; the stable sort keeps the trial order among equals.
        for costs, keys, pair in sorted(candidates, key=lambda candidate: sum(candidate[0])):
            if sum(costs) < cost and all(map(self._certified, keys, pair)):
                if all(self._certified(unit.key, unit.matrix) for unit in units):
                    return list(zip(pair, keys, costs))
                # Failed verification makes the original counts unreliable; leave the pair alone.
                break
        return None

    def _cost(self, key, matrix) -> int:
        """The CX count of the synthesis of ``matrix``.  The synthesis is kept with it until
        :meth:`_certified` replaces it by the result of its check."""
        if key not in self._synthesis_of:
            synthesis = _DECOMPOSER(matrix, use_dag=True)
            self._synthesis_of[key] = [synthesis.count_ops().get("cx", 0), synthesis]
        return self._synthesis_of[key][0]

    def _certified(self, key, matrix) -> bool:
        """Whether the synthesis counted by :meth:`_cost` reproduces ``matrix``."""
        self._cost(key, matrix)
        entry = self._synthesis_of[key]
        if not isinstance(entry[1], bool):
            first = entry[1].qubits[0]
            built = np.exp(1j * entry[1].global_phase) * _I4
            for node in entry[1].topological_op_nodes():
                gate, qargs = node.matrix, node.qargs
                if len(qargs) == 2:
                    built = (gate if qargs[0] == first else _SWAP @ gate @ _SWAP) @ built
                # Row indices are (qubit 1, qubit 0); reshape to multiply the gate's own qubit.
                elif qargs[0] == first:
                    built = (gate @ built.reshape(2, 2, 4)).reshape(4, 4)
                else:
                    built = (gate @ built.reshape(2, 8)).reshape(4, 4)
            entry[1] = bool(np.abs(built - matrix).max() <= _SYNTHESIS_ATOL)
        return entry[1]


def _on(op, slot):
    """Embed a one-qubit operator in a two-qubit matrix, with slot 0 the low bit."""
    out = np.zeros((4, 4), dtype=complex)
    if slot == 0:
        out[:2, :2] = out[2:, 2:] = op
    else:
        out[::2, ::2] = out[1::2, 1::2] = op
    return out


def _product(nodes, slot_of):
    """Original run product, grouping independent one-qubit factors before each 2q gate."""
    matrix, local = _I4, [_I2, _I2]
    for node in nodes:
        slots = [slot_of[qubit] for qubit in node.qargs]
        if len(slots) == 1:
            slot = slots[0]
            local[slot] = node.matrix if local[slot] is _I2 else node.matrix @ local[slot]
            continue
        gate = node.matrix if slots == [0, 1] else _SWAP @ node.matrix @ _SWAP
        for slot in (1, 0):
            if local[slot] is not _I2:
                gate = gate @ _on(local[slot], slot)
        matrix = gate if matrix is _I4 else gate @ matrix
        local = [_I2, _I2]
    gate = _I4
    for slot in (1, 0):
        if local[slot] is not _I2:
            factor = _on(local[slot], slot)
            gate = factor if gate is _I4 else gate @ factor
    return gate if matrix is _I4 else matrix if gate is _I4 else gate @ matrix


def _collect_units(dag: DAGCircuit) -> tuple[list[_Block], list[list[_Block | None]]]:
    """Retain original positions and recover all readable runs on a mismatched pair."""
    wire_of = {qubit: index for index, qubit in enumerate(dag.qubits)}
    runs, by_pair, mismatched = [], defaultdict(list), set()
    for run in dag.collect_2q_runs():
        first = next((node for node in run if len(node.qargs) == 2), None)
        if first is None:
            continue
        pair = tuple(sorted(wire_of[q] for q in first.qargs))
        if not all(
            (node.is_standard_gate() and all(isinstance(param, float) for param in node.params))
            or isinstance(node.op, UnitaryGate)
            for node in run
        ):
            mismatched.add(pair)
            continue
        runs.append(run)
        by_pair[pair].append(run)
    consolidate = ConsolidateBlocks(force_consolidate=True)
    consolidate.property_set["block_list"], consolidate.property_set["run_list"] = runs, []
    # Clone the graph and its node indices; consolidation reads shared operations and
    # replaces scratch nodes without modifying the operations or the original graph.
    scratch = consolidate.run(copy.copy(dag))
    retained = defaultdict(list)
    for node in scratch.topological_op_nodes():
        if len(node.qargs) == 2 and isinstance(node.op, UnitaryGate):
            wires = tuple(wire_of[q] for q in node.qargs)
            matrix = np.asarray(node.matrix)
            pair = tuple(sorted(wires))
            retained[pair].append(matrix if wires == pair else _SWAP @ matrix @ _SWAP)
    mismatched |= {
        pair
        for pair in by_pair.keys() | retained.keys()
        if len(by_pair[pair]) != len(retained[pair])
    }
    # Recover the entire pair; never align a partial native list or drop an original run.
    block_of = {}
    for wires, originals in by_pair.items():
        matrices = retained[wires]
        if wires in mismatched:
            slots = {dag.qubits[wire]: slot for slot, wire in enumerate(wires)}
            matrices = [_product(run, slots) for run in originals]
        for run, matrix in zip(originals, matrices):
            block = _Block(wires, {}, matrix)
            block.nodes = run
            block_of.update((node._node_id, block) for node in run)
    blocks, sequences = [], [[] for _ in dag.qubits]
    for node in dag.topological_op_nodes():
        block = block_of.get(node._node_id)
        for qubit in node.qargs:
            wire = wire_of[qubit]
            if block is None or wire not in block.at:
                if block is not None:
                    if not block.at:
                        blocks.append(block)
                    block.at[wire] = len(sequences[wire])
                sequences[wire].append(block)
    # Axis transport and the worklist use positions in the same order as block.wires.
    for block in blocks:
        block.at = tuple(block.at[wire] for wire in block.wires)
    return blocks, sequences


def _write_back(dag: DAGCircuit, blocks: list[_Block], synthesis) -> bool:
    """Replace changed blocks, returning whether any synthesis was written."""
    written = False
    initial_phase, phases = dag.global_phase, []
    for block in blocks:
        wire_pos_map = {dag.qubits[wire]: index for index, wire in enumerate(block.wires)}
        gate = UnitaryGate(block.matrix, check_input=False)
        # Blocks come from collect_2q_runs, so replacing one cannot create a cycle.
        node = dag.replace_block_with_op(block.nodes, gate, wire_pos_map, cycle_check=False)
        if synthesis is not None:
            target, basis_gates, edges, approximation_degree = synthesis
            # Synthesis reads only this block's edges; a call with the whole set copies it.
            local_edges = edges & {block.wires, block.wires[::-1]}
            synthesized = synthesize_unitary_matrix(
                block.matrix,
                list(block.wires),
                target,
                basis_gates,
                local_edges,
                approximation_degree,
            )
            phases.append(synthesized.global_phase)
            dag.substitute_node_with_dag(node, synthesized)
            written = True
    if written:
        if isinstance(initial_phase, float):
            initial_phase = atan2(sin(initial_phase), cos(initial_phase))
        total = fsum(phases)
        reduced = atan2(sin(total), cos(total))
        dag.global_phase = initial_phase + reduced + fsum(chain(phases, (-total,)))
    return written
