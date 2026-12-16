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

"""Simplification of controlled X gates after explicit resets."""

from __future__ import annotations

from qiskit.circuit import Measure, QuantumCircuit, Reset
from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary
from qiskit.circuit.library import CXGate, XGate
from qiskit.converters import circuit_to_dag
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler.basepasses import TransformationPass
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes.basis import BasisTranslator
from qiskit.transpiler.target import Target

_DIAGONAL = {"id", "z", "s", "sdg", "t", "tdg", "p", "u1", "rz"}
_RESET_TYPES = (Reset, type(Reset()))
_MEASURE_TYPES = (Measure, type(Measure()))


def _simplifications(dag):
    """Yield each gate to simplify and the indices of its remaining wires, in gate order."""
    known = {}
    for node in dag.topological_op_nodes():
        name = node.name
        qubits = node.qargs
        if name == "reset" and type(node.op) in _RESET_TYPES:
            known[qubits[0]] = 0
            continue
        if not known:
            continue
        if name == "measure" and type(node.op) in _MEASURE_TYPES:
            continue
        if node.is_standard_gate():
            if name in _DIAGONAL:
                continue
            if name == "x":
                if qubits[0] in known:
                    known[qubits[0]] ^= 1
                continue
            if name in ("cx", "ccx"):
                controls = [known.get(q) for q in qubits[:-1]]
                target = qubits[-1]
                if 0 in controls:
                    yield node, ()
                elif None in controls:
                    known.pop(target, None)
                    if 1 in controls:
                        yield node, (controls.index(None), len(controls))
                else:
                    if target in known:
                        known[target] ^= 1
                    yield node, (len(controls),)
                continue

        # Barriers and unsupported operations invalidate only the wires they touch.
        for qubit in qubits:
            known.pop(qubit, None)


class PropagateResetValues(TransformationPass):
    """A pass that simplifies CX and CCX gates whose controls have known values after resets.

    Each qubit starts with an unknown value. A reset sets the value to zero.
    The pass removes a CX or CCX gate if any control is zero and drops controls
    whose value is one.
    It keeps the resets and tracks the effect of each X, CX, and CCX on the target.

    Computational-basis measurements and the single-qubit gates ``id``, ``z``, ``s``, ``sdg``,
    ``t``, ``tdg``, ``p``, ``u1``, and ``rz`` preserve known values. All other operations,
    including barriers and gates with open controls, invalidate values on their qubits.
    The pass does not inspect control-flow blocks or custom definitions.

    Preset pass managers omit this pass at every optimization level. Append it to
    ``pre_init`` to simplify CCX gates before decomposition.

    .. code-block:: python

        from qiskit import QuantumCircuit
        from qiskit.transpiler import PassManager, generate_preset_pass_manager
        from qiskit.transpiler.passes import PropagateResetValues

        circuit = QuantumCircuit(3)
        circuit.reset(0)
        circuit.x(0)
        circuit.ccx(0, 1, 2)  # The first control is 1, so this becomes CX(1, 2).

        basis = ["rz", "sx", "x", "cx"]
        pm = generate_preset_pass_manager(
            optimization_level=2, basis_gates=basis, qubits_initially_zero=False
        )
        if pm.pre_init is None:
            pm.pre_init = PassManager()
        pm.pre_init.append(PropagateResetValues(basis_gates=basis))
        result = pm.run(circuit)
    """

    def __init__(self, basis_gates: list[str] | None = None, target: Target | None = None):
        """Configure which replacement gates the pass can introduce.

        Args:
            basis_gates: Basis gate names. The pass introduces X or CX only if it is
                in the basis or :class:`.BasisTranslator` can translate it with the
                session equivalence library. An empty or unspecified basis permits both.
            target: Use the target's operation names in place of ``basis_gates``.
                The pass runs before layout and does not check physical qubit constraints.
        """
        super().__init__()
        self._basis = set(target.operation_names if target is not None else basis_gates or ())

    def _can_insert(self, gate):
        if not self._basis or gate.name in self._basis:
            return True
        circuit = QuantumCircuit(gate.num_qubits)
        circuit.append(gate, range(gate.num_qubits))
        try:
            BasisTranslator(SessionEquivalenceLibrary, list(self._basis)).run(
                circuit_to_dag(circuit)
            )
        except TranspilerError:
            return False
        return True

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        """Simplify controlled X gates in the top-level circuit.

        Args:
            dag: The input circuit.

        Returns:
            The circuit with redundant controls removed.
        """
        if "reset" not in dag.count_ops(recurse=False):
            return dag

        # Propagate the effects of the original gates even if the basis rules out a rewrite.
        edits = list(_simplifications(dag))
        supported = {}
        replacements = {}
        for node, wires in edits:
            if not wires:
                dag.remove_op_node(node)
                continue
            gate = XGate() if len(wires) == 1 else CXGate()
            if gate.name not in supported:
                supported[gate.name] = self._can_insert(gate)
            if not supported[gate.name]:
                continue

            # Keep dropped controls idle so the default wire map preserves the operand order.
            width = len(node.qargs)
            if (width, wires) not in replacements:
                circuit = QuantumCircuit(width)
                circuit.append(gate, wires)
                replacements[width, wires] = circuit_to_dag(circuit)
            dag.substitute_node_with_dag(node, replacements[width, wires])
        return dag
