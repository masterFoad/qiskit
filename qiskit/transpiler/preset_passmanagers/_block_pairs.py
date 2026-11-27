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

"""Resynthesize pairs of two-qubit blocks separated by other gates.

A block is a run of gates on two wires, held as one 4x4 matrix.  Take blocks ``B`` and ``P`` on
wires ``(a, b)`` with other blocks, the gap, between them.  An operator ``n . (X, Y, Z)`` on one
wire, ``n`` a real unit vector, is called a direction and stored as ``n``.  The helper gate
``g(u, v) = (1 + u + v - u v) / 2`` is its own inverse and costs one CX (CZ is ``g(Z, Z)``), so
``g; g`` can be inserted after ``B``.  One copy stays with ``B``.  The other is pushed through
the gap, one block and one wire at a time: a gap block must turn the direction into a direction
on the same wire, within ``_COMMUTE_ATOL``.  What comes out is joined to ``P``::

    B; gap; P    ==    (B; g(s_a, s_b)); gap; (g(t_a, t_b); P)

A wire starts free, with X, Y and Z as candidates.  The first gap block that passes only one
direction fixes the start to it, whether or not it is X, Y or Z.  A block that passes none, or
an operation that is not a block, ends the search.

Costs are CX counts from ``TwoQubitBasisDecomposer``; the first lowest-count improvement wins,
and the syntheses of all four matrices must reproduce them within ``_SYNTHESIS_ATOL``: counts
alone can be too low (https://github.com/Qiskit/qiskit/issues/17443).  Lower bounds from
``two_qubit_local_invariants`` skip candidates that cannot lower the count.

Blocks are collected once with ``DAGCircuit.collect_2q_runs`` and ``ConsolidateBlocks`` on a
copy.  Every pair is tried once; a rewrite retries the pairs with a rewritten block at an end or
in a gap.  Each rewrite lowers the total CX count, so the work ends.  Changed blocks use the
configured ``approximation_degree``, as ``UnitarySynthesis`` does, followed by
``Optimize1qGatesDecomposition``; without a target or basis gates they stay ``UnitaryGate``
instructions.  A circuit without a rewrite is returned unchanged.
"""

from __future__ import annotations

import copy
from collections import defaultdict, deque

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

# How far (Frobenius norm) a pushed operator may be from an operator on its own wire.
_COMMUTE_ATOL = 1e-12
# The longest gap searched, in operations per wire; it bounds the work on all-to-all inputs.
_MAX_GAP = 400
# These gates are locally equivalent to CX, so compare their synthesis costs by CX count.
_CX_EQUIVALENT = frozenset({"cx", "cz", "ecr"})
# How closely a synthesis must reproduce the matrix it was priced for, entry by entry.
_SYNTHESIS_ATOL = 1e-10
# A matrix within _SYNTHESIS_ATOL of another has local invariants within about 5e-8 of its own.
_INVARIANT_ATOL = 1e-6
# A run removed by consolidation may be crossed only if it is identity up to phase this closely.
_IDENTITY_ATOL = 1e-14
_DECOMPOSER = two_qubit_cnot_decompose
_I2, _I4 = np.eye(2, dtype=complex), np.eye(4, dtype=complex)
_SWAP = _I4[[0, 2, 1, 3]]
_PAULIS = np.array([_I2, [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
# Per qubit of a block (0 is the low bit, the lower wire): in _OWN X, Y and Z on that qubit, in
# _BOTH the twelve Pauli products that act on the other qubit, each as a row of 16 numbers.
_OWN = np.array(
    [[np.kron(_I2, p).ravel() for p in _PAULIS[1:]], [np.kron(p, _I2).ravel() for p in _PAULIS[1:]]]
)
_BOTH = np.array(
    [
        [np.kron(q, p).ravel() for q in _PAULIS[1:] for p in _PAULIS],
        [np.kron(p, q).ravel() for q in _PAULIS[1:] for p in _PAULIS],
    ]
)
# A wire before any gap block: (key, start directions, current directions), one per column.
# The arrays are shared by every run and must never be written.
_EYE3 = np.eye(3)
_EYE3.setflags(write=False)
_FREE = (b"", _EYE3, _EYE3)


def _axis_maps(matrices):
    """How each 4x4 matrix moves the directions of each of its two qubits.

    Per matrix and qubit: ``count``, how many independent directions come out on the same qubit
    alone (0, 1 or 3); ``axis``, that direction when ``count`` is 1; ``leak``, with
    ``norm(leak @ n)`` the Frobenius norm of the part of direction ``n`` that comes out acting on
    the other qubit; and ``image``, with ``image @ n`` what comes out on the same qubit."""
    adjoints = matrices.conj().swapaxes(-1, -2)[:, None, None]
    moved = matrices[:, None, None] @ _OWN.reshape(2, 3, 4, 4) @ adjoints
    moved = moved.reshape(-1, 2, 3, 16)
    # Coefficients in the Pauli basis, real because the moved operators are Hermitian.  A Pauli
    # product has Frobenius norm 2.
    image = (moved @ _OWN.conj().swapaxes(-1, -2)).real.swapaxes(-1, -2) / 4
    spread = (moved @ _BOTH.conj().swapaxes(-1, -2)).real.swapaxes(-1, -2) / 2
    _, values, right = np.linalg.svd(spread, full_matrices=False)
    count = np.count_nonzero(values <= _COMMUTE_ATOL, axis=-1)
    # Two such directions imply the third, so a count of two is round-off: use none.
    count = np.where(count == 2, 0, count)
    # Singular values are sorted largest first, so the last row of ``right`` is the axis.
    return count, right[..., 2, :], values[..., None] * right, image


def _step(state, count, axis, leak, image):
    """A wire's state after one more gap block, or None if the block ends the search."""
    _, start, current = state
    if current.shape[1] == 3 and count != 3:
        if count == 0:
            return None
        # The block passes one direction only: find where it was at the start of the gap.
        pick = current.T @ axis
        pick /= np.linalg.norm(pick)
        start, current = start @ pick[:, None], current @ pick[:, None]
    moved = image @ current
    norms = np.linalg.norm(moved, axis=0)
    if np.linalg.norm(leak @ current) + 2 * np.linalg.norm(norms - 1) > _COMMUTE_ATOL:
        return None
    current = moved / norms
    return start.tobytes() + current.tobytes(), start, current


def _bound(matrix) -> int:
    """A lower bound on the CX count of a synthesis within ``_SYNTHESIS_ATOL`` of ``matrix``.

    With the local invariants ``G1`` and ``G2``, fewer than three CX gates need ``G1`` real and
    nonnegative; one CX gate has ``(G1, G2) = (0, 1)`` and none has ``(1, 3)``."""
    real, imaginary, second = two_qubit_local_invariants(matrix)
    if abs(imaginary) > _INVARIANT_ATOL or real < -_INVARIANT_ATOL:
        return 3
    if abs(real - 1) <= _INVARIANT_ATOL and abs(second - 3) <= _INVARIANT_ATOL:
        return 0
    if abs(real) <= _INVARIANT_ATOL and abs(second - 1) <= _INVARIANT_ATOL:
        return 1
    return 2


class _Block:
    """A run of gates on two wires as one matrix (qubit 0 is the lower wire).  ``at`` is its
    position on each wire, ``key`` its matrix bytes, ``nodes`` its gates in the circuit, and
    ``before`` and ``after`` the neighboring blocks on the same wires that it pairs with, set
    when the gap between them is at most ``_MAX_GAP``.
    ``cost`` is the CX count of the matrix once it has been priced, and ``changed`` says whether
    a rewrite replaced the matrix, so that the block must be written back."""

    __slots__ = ("after", "at", "before", "changed", "cost", "key", "matrix", "nodes", "wires")

    def __init__(self, wires, at, matrix):
        self.wires, self.at, self.matrix, self.key = wires, at, matrix, matrix.tobytes()
        self.nodes = self.cost = self.before = self.after = None
        self.changed = False


class _ResynthesizeBlockPairs(TransformationPass):
    """Resynthesize pairs of two-qubit blocks separated by gates on other qubit pairs in a
    physical circuit.  Pairs are found and rewritten only in the top-level circuit; the
    single-qubit cleanup after synthesis runs on the whole circuit, as in the presets."""

    def __init__(
        self,
        target: Target | None = None,
        basis_gates: list[str] | None = None,
        coupling_map: CouplingMap | None = None,
        approximation_degree: float | None = 1.0,
    ):
        """
        Args:
            target: the target of the circuit.  Costs are CX counts, so its two-qubit gates
                should be ``cx``, ``cz`` or ``ecr``.
            basis_gates: the basis gates, used without a target.
            coupling_map: the coupling map, used without a target.
            approximation_degree: the approximation degree of the synthesis of changed blocks.
        """
        super().__init__()
        # Per-run caches, by matrix bytes: axis maps, wire states, rewrites and syntheses.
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
        # The number of different pairs on each wire ends the walk in ``_spanning`` early.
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
        # The sequences hold circuit nodes and the caches one synthesis per priced matrix.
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
        """The first blocks of the pairs that have ``unit`` in a gap: on each wire of ``unit``,
        the nearest earlier block of every other pair on that wire."""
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
        """Apply the cheapest certified rewrite of the pair; False when none lowers its cost."""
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
        # Both new matrices are met in the gaps of the pairs retried next: one batch for both.
        self._classify((block, partner))
        return True

    def _cheapest(self, block, partner, states):
        """First lowest-cost improvement as (matrix, key, cost) per block, or None."""
        sides = []
        for qubit, (_, start, current) in enumerate(states):
            # Per candidate the start and end directions as 4x4 operators on this qubit.
            ends = np.stack((start.T, current.T), axis=1)
            sides.append((ends @ _OWN[qubit]).reshape(-1, 2, 4, 4))
        # One helper gate per pair of candidates, the lower wire's in the outer loop.
        a, b = sides[0][:, None], sides[1][None, :]
        helpers = ((_I4 + a + b - a @ b) / 2).reshape(-1, 2, 4, 4)
        # g(s_a, s_b) follows the block; g(t_a, t_b) precedes its partner.
        matrices = list(zip(helpers[:, 0] @ block.matrix, partner.matrix @ helpers[:, 1]))
        bounds = [_bound(first) + _bound(second) for first, second in matrices]
        units = (block, partner)
        # A block that was not synthesized yet costs at most three.
        if min(bounds) >= sum(3 if unit.cost is None else unit.cost for unit in units):
            return None
        for unit in units:
            if unit.cost is None:
                # A bound of three is the cost: no synthesis uses more.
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
                # The counts of the present blocks cannot be trusted: leave the pair alone.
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
                # A single-qubit gate acts on the rows of its own bit of the row index.
                if len(qargs) == 2:
                    built = (gate if qargs[0] == first else _SWAP @ gate @ _SWAP) @ built
                elif qargs[0] == first:
                    built = (gate @ built.reshape(2, 2, 4)).reshape(4, 4)
                else:
                    built = (gate @ built.reshape(2, 8)).reshape(4, 4)
            entry[1] = bool(np.abs(built - matrix).max() <= _SYNTHESIS_ATOL)
        return entry[1]


def _inexact_identity(run, pair, wire_of) -> bool:
    """Whether a removable run on ``pair`` exceeds ``_IDENTITY_ATOL`` from identity up to phase."""
    matrix = _I4
    for node in run:
        gate = node.matrix
        if gate is None:
            return True
        wires = [pair.index(wire_of[qubit]) for qubit in node.qargs]
        if wires == [1, 0]:
            gate = _SWAP @ gate @ _SWAP
        elif wires == [0]:
            gate = np.kron(_I2, gate)
        elif wires == [1]:
            gate = np.kron(gate, _I2)
        matrix = gate @ matrix
    trace = np.trace(matrix) / 4
    # ConsolidateBlocks removes a run whose |trace| / 4 is above about 1 - 6e-13.
    if abs(trace) <= 1 - 1e-11:
        return False
    return np.abs(matrix - trace / abs(trace) * _I4).max() > _IDENTITY_ATOL


def _collect_units(dag: DAGCircuit) -> tuple[list[_Block], list[list[_Block | None]]]:
    """The pairable blocks in circuit order, and per wire the sequence of blocks on it.  None in
    a sequence is an operation the pass cannot read; it ends every search that reaches it."""
    wire_of = {qubit: index for index, qubit in enumerate(dag.qubits)}
    runs, runs_on, unread, closed = [], defaultdict(list), set(), set()
    for run in dag.collect_2q_runs():
        first = next((node for node in run if len(node.qargs) == 2), None)
        if first is not None:
            pair = tuple(sorted(wire_of[q] for q in first.qargs))
            if all(node.is_standard_gate() or isinstance(node.op, UnitaryGate) for node in run):
                runs.append(run)
                runs_on[pair].append(run)
            else:
                # A run with another kind of gate is not read, and its pair forms no pairs.
                unread.add(pair)
    consolidate = ConsolidateBlocks(force_consolidate=True)
    consolidate.property_set["block_list"] = runs
    consolidate.property_set["run_list"] = []
    scratch = consolidate.run(copy.deepcopy(dag))
    # Read only actual UnitaryGate blocks, including when another operation has the same name.
    blocks, found, sequences = [], defaultdict(list), [[] for _ in dag.qubits]
    for node in scratch.topological_op_nodes():
        wires = tuple(wire_of[q] for q in node.qargs)
        unit = None
        if len(wires) == 2 and isinstance(node.op, UnitaryGate):
            pair = tuple(sorted(wires))
            matrix = np.asarray(node.matrix) if wires == pair else _SWAP @ node.matrix @ _SWAP
            unit = _Block(pair, tuple(len(sequences[wire]) for wire in pair), matrix)
            blocks.append(unit)
            found[pair].append(unit)
        for wire in wires:
            sequences[wire].append(unit)
    # Blocks and runs on a pair are matched by position.  That fails when the pair has an unread
    # run, or when consolidation removed a run, which then has an unknown position: the pair's
    # remaining blocks are left out of both endpoints and gaps.  The wires of a removed run stay
    # open only if the run is the identity up to phase within ``_IDENTITY_ATOL``.
    for pair in found.keys() | runs_on.keys():
        if pair in unread or len(found[pair]) != len(runs_on[pair]):
            if any(_inexact_identity(run, pair, wire_of) for run in runs_on[pair]):
                closed.update(pair)
            for unit in found[pair]:
                for wire, at in zip(unit.wires, unit.at):
                    sequences[wire][at] = None
        else:
            for unit, run in zip(found[pair], runs_on[pair]):
                unit.nodes = run
    # Only the blocks that were matched to their runs have ``nodes``.
    return [
        unit for unit in blocks if unit.nodes is not None and closed.isdisjoint(unit.wires)
    ], sequences


def _write_back(dag: DAGCircuit, blocks: list[_Block], synthesis) -> bool:
    """Replace changed blocks, returning whether any synthesis was written."""
    for block in blocks:
        wire_pos_map = {dag.qubits[wire]: index for index, wire in enumerate(block.wires)}
        gate = UnitaryGate(block.matrix, check_input=False)
        node = dag.replace_block_with_op(block.nodes, gate, wire_pos_map, cycle_check=False)
        if synthesis is not None:
            target, basis_gates, edges, approximation_degree = synthesis
            # Synthesis reads only this block's edges; a call with the whole set copies it.
            edges = edges & {block.wires, block.wires[::-1]}
            synthesized = synthesize_unitary_matrix(
                block.matrix, list(block.wires), target, basis_gates, edges, approximation_degree
            )
            dag.substitute_node_with_dag(node, synthesized)
    return synthesis is not None and bool(blocks)
