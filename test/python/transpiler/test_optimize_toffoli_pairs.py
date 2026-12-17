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

"""Test the OptimizeToffoliPairs pass."""

import random
import unittest

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Parameter
from qiskit.circuit.library import CCXGate, CXGate
from qiskit.converters import circuit_to_dag
from qiskit.quantum_info import Operator
from qiskit.transpiler import PassManager, Target, generate_preset_pass_manager
from qiskit.transpiler.passes import InverseCancellation, OptimizeToffoliPairs
from test import QiskitTestCase


class TestOptimizeToffoliPairs(QiskitTestCase):
    """Test the OptimizeToffoliPairs pass."""

    def assert_rewritten(self, circuit, expected, **pass_arguments):
        """Check the output circuit and its unitary, including the global phase."""
        result = OptimizeToffoliPairs(**pass_arguments)(circuit)
        self.assertEqual(result, expected)
        self.assertEqual(Operator(result), Operator(circuit))

    def assert_unchanged(self, circuit, **pass_arguments):
        """Check that the pass returns the circuit as it is."""
        self.assertEqual(OptimizeToffoliPairs(**pass_arguments)(circuit), circuit)

    # Both Toffoli gates are removed.

    def test_remove_pair_around_gate_on_target(self):
        """A CX gate onto the target commutes with the Toffoli gate."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.cx(3, 2)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(4)
        expected.cx(3, 2)
        self.assert_rewritten(circuit, expected)

    def test_remove_pair_with_swapped_controls(self):
        """The order of the two controls does not matter."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.ccx(1, 0, 2)
        self.assert_rewritten(circuit, QuantumCircuit(3), max_gap=0)

    def test_remove_pair_around_diagonal_on_control(self):
        """The controls have the same values at both diagonal gates."""
        theta = Parameter("θ")
        circuit = QuantumCircuit(4)
        expected = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        for each in (circuit, expected):
            each.t(0)
            each.cp(theta, 1, 3)
            each.id(2)
        circuit.ccx(0, 1, 2)
        self.assertEqual(OptimizeToffoliPairs()(circuit), expected)
        self.assert_rewritten(circuit.assign_parameters([0.5]), expected.assign_parameters([0.5]))

    def test_independent_input_to_cx(self):
        """The gates that prepare a separate CX control can run before the pair."""
        for leading_x in (False, True):
            with self.subTest(leading_x=leading_x):
                circuit = QuantumCircuit(4)
                if leading_x:
                    circuit.x(0)
                expected = circuit.copy()
                circuit.ccx(0, 1, 2)
                for each in (circuit, expected):
                    each.h(3)
                    each.t(3)
                    each.cx(3, 2)
                circuit.ccx(0, 1, 2)
                self.assert_rewritten(circuit, expected, max_gap=1)

    def test_independent_output_of_cx(self):
        """An operation on an external control can run after the second Toffoli."""
        for measure in (False, True):
            with self.subTest(measure=measure):
                circuit = QuantumCircuit(5, 1)
                expected = QuantumCircuit(5, 1)
                circuit.ccx(0, 1, 2)
                for each in (circuit, expected):
                    each.cx(3, 2)
                    each.cx(4, 2)
                circuit.ccx(0, 1, 2)
                for each in (circuit, expected):
                    if measure:
                        each.measure(3, 0)
                    else:
                        each.h(3)
                self.assert_unchanged(circuit, max_gap=2)
                self.assertEqual(OptimizeToffoliPairs(max_gap=3)(circuit), expected)

    def test_remove_pair_around_restored_control(self):
        """The gap restores a control before the second Toffoli gate."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.x(0)
        circuit.cx(0, 3)
        circuit.x(0)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(4)
        expected.x(0)
        expected.cx(0, 3)
        expected.x(0)
        self.assert_rewritten(circuit, expected)

    def test_inverse_cancellation_in_pipeline(self):
        """Only an explicit inverse cancellation pass removes the Hadamard gates."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.h(2)
        circuit.h(2)
        circuit.cx(3, 2)
        circuit.ccx(0, 1, 2)
        self.assert_unchanged(circuit)

        expected = QuantumCircuit(4)
        expected.cx(3, 2)
        manager = PassManager([InverseCancellation(), OptimizeToffoliPairs()])
        self.assertEqual(manager.run(circuit), expected)

    # The pair becomes one CX gate.

    def test_flipped_control_leaves_cx(self):
        """If a control is flipped in the gap, the pair acts as a CX from the other control."""
        for flipped, other in ((0, 1), (1, 0)):
            with self.subTest(flipped=flipped):
                circuit = QuantumCircuit(3)
                circuit.ccx(0, 1, 2)
                circuit.x(flipped)
                circuit.ccx(0, 1, 2)

                expected = QuantumCircuit(3)
                expected.x(flipped)
                expected.cx(other, 2)
                self.assert_rewritten(circuit, expected)
                # The pipeline handles translation of the new CX gate.
                self.assert_rewritten(circuit, expected, basis_gates=["ccx", "x"])

    def test_cx_replaces_second_toffoli_gate(self):
        """The CX gate reads its control after the gap, so it replaces the second Toffoli gate."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.x(0)
        circuit.ccx(0, 3, 1)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(4)
        expected.x(0)
        expected.ccx(0, 3, 1)
        expected.cx(1, 2)
        self.assert_rewritten(circuit, expected)

    def test_control_changed_by_another_qubit(self):
        """The pair acts as a Toffoli gate from the other qubit, which is not a rewrite."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.cx(3, 0)
        circuit.ccx(0, 1, 2)
        self.assert_unchanged(circuit)

    # Both Toffoli gates become RCCX gates.

    def test_rccx_around_diagonal_gate(self):
        """A diagonal gate on the target permits the RCCX rewrite."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.rz(0.25, 2)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(3)
        expected.rccx(0, 1, 2)
        expected.rz(0.25, 2)
        expected.rccx(0, 1, 2)
        self.assert_rewritten(circuit, expected)

    def test_phase_on_control_that_depends_on_target(self):
        """A control can depend on the target at the diagonal gate."""
        circuit = QuantumCircuit(3)
        expected = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        expected.rccx(0, 1, 2)
        for each in (circuit, expected):
            each.cx(2, 0)
            each.t(0)
            each.cx(2, 0)
        circuit.ccx(0, 1, 2)
        expected.rccx(0, 1, 2)
        self.assert_rewritten(circuit, expected)

    def test_rccx_around_parameterized_diagonal_gate(self):
        """The angle of a diagonal gate does not have to be known."""
        theta = Parameter("θ")
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.cp(theta, 1, 2)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(3)
        expected.rccx(0, 1, 2)
        expected.cp(theta, 1, 2)
        expected.rccx(0, 1, 2)
        result = OptimizeToffoliPairs()(circuit)
        self.assertEqual(result, expected)
        self.assertEqual(
            Operator(result.assign_parameters([0.25])), Operator(circuit.assign_parameters([0.25]))
        )

    def test_rccx_around_gates_controlled_by_pair(self):
        """The external CX targets do not count toward the RCCX qubit limit."""
        circuit = QuantumCircuit(5)
        expected = QuantumCircuit(5)
        circuit.ccx(0, 1, 2)
        expected.rccx(0, 1, 2)
        for other in (3, 4):
            circuit.cx(2, other)
            expected.cx(2, other)
        circuit.ccx(0, 1, 2)
        expected.rccx(0, 1, 2)
        self.assert_rewritten(circuit, expected, max_qubits=3)

    def test_rccx_with_indirect_target_dependency(self):
        """Qubit 4 still depends on the first Toffoli gate after qubit 3 is restored."""
        circuit = QuantumCircuit(5)
        expected = QuantumCircuit(5)
        circuit.ccx(0, 1, 2)
        expected.rccx(0, 1, 2)
        for each in (circuit, expected):
            each.cx(2, 3)
            each.cx(3, 4)
            each.cx(2, 3)
        circuit.ccx(0, 1, 2)
        expected.rccx(0, 1, 2)
        self.assert_rewritten(circuit, expected)

    def test_rccx_around_hadamard_on_external_target(self):
        """A Hadamard gate on an external CX target preserves the RCCX phases."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.cx(2, 3)
        circuit.h(3)
        circuit.cx(2, 3)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(4)
        expected.rccx(0, 1, 2)
        expected.cx(2, 3)
        expected.h(3)
        expected.cx(2, 3)
        expected.rccx(0, 1, 2)
        self.assert_rewritten(circuit, expected)

    def test_rccx_around_measurement_on_external_target(self):
        """A measurement on an external CX target preserves the RCCX phases."""
        circuit = QuantumCircuit(4, 1)
        circuit.ccx(0, 1, 2)
        circuit.cx(2, 3)
        circuit.measure(3, 0)
        circuit.cx(2, 3)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(4, 1)
        expected.rccx(0, 1, 2)
        expected.cx(2, 3)
        expected.measure(3, 0)
        expected.cx(2, 3)
        expected.rccx(0, 1, 2)
        self.assertEqual(OptimizeToffoliPairs()(circuit), expected)

    def test_rccx_around_restored_control(self):
        """The RCCX rule accepts a temporary change to a control."""
        circuit = QuantumCircuit(5)
        circuit.ccx(0, 1, 2)
        circuit.t(2)
        circuit.cx(3, 1)
        circuit.cx(1, 4)
        circuit.cx(3, 1)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(5)
        expected.rccx(0, 1, 2)
        expected.t(2)
        expected.cx(3, 1)
        expected.cx(1, 4)
        expected.cx(3, 1)
        expected.rccx(0, 1, 2)
        self.assert_rewritten(circuit, expected)

    def test_rccx_with_second_control_first(self):
        """Both RCCX gates need the same control order, with qubit 1 first."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.t(2)
        circuit.x(1)
        circuit.ccx(1, 3, 0)
        circuit.x(1)
        circuit.ccx(1, 0, 2)

        expected = QuantumCircuit(4)
        expected.rccx(1, 0, 2)
        expected.t(2)
        expected.x(1)
        expected.ccx(1, 3, 0)
        expected.x(1)
        expected.rccx(1, 0, 2)
        self.assert_rewritten(circuit, expected)

    def test_rccx_around_rewritten_pair(self):
        """The outer pair encloses the RCCX gates from an earlier rewrite."""
        circuit = QuantumCircuit(5)
        circuit.ccx(0, 1, 2)
        circuit.ccx(2, 3, 4)
        circuit.t(4)
        circuit.ccx(2, 3, 4)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(5)
        expected.rccx(0, 1, 2)
        expected.rccx(2, 3, 4)
        expected.t(4)
        expected.rccx(2, 3, 4)
        expected.rccx(0, 1, 2)
        self.assert_rewritten(circuit, expected)

    def test_no_rccx_if_ccx_is_a_basis_gate(self):
        """A native CCX gate disables only the RCCX rule."""
        target = Target(num_qubits=4)
        target.add_instruction(CCXGate())
        target.add_instruction(CXGate())
        for arguments in ({"basis_gates": ["ccx", "cx"]}, {"target": target}):
            with self.subTest(arguments=arguments):
                circuit = QuantumCircuit(4)
                circuit.ccx(0, 1, 2)
                circuit.t(2)
                circuit.ccx(0, 1, 2)
                self.assert_unchanged(circuit, **arguments)

                circuit = QuantumCircuit(4)
                circuit.ccx(0, 1, 2)
                circuit.cx(3, 2)
                circuit.ccx(0, 1, 2)
                expected = QuantumCircuit(4)
                expected.cx(3, 2)
                self.assert_rewritten(circuit, expected, **arguments)

    def test_target_replaces_basis_gates(self):
        """The operation names of a target are used in place of the basis gates."""
        target = Target.from_configuration(basis_gates=["cx", "h", "t", "tdg"], num_qubits=3)
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.t(2)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(3)
        expected.rccx(0, 1, 2)
        expected.t(2)
        expected.rccx(0, 1, 2)
        self.assert_rewritten(circuit, expected, basis_gates=["ccx"], target=target)

    # Pairs that the pass does not rewrite.

    def test_other_operation_on_pair(self):
        """Unsupported operations on the pair prevent a rewrite."""
        opaque = QuantumCircuit(1, name="z")
        opaque.h(0)

        def control_flow(circuit):
            with circuit.if_test((circuit.clbits[0], True)):
                circuit.x(2)

        operations = {
            "hadamard": lambda circuit: circuit.h(2),
            "swap": lambda circuit: circuit.swap(2, 3),
            "open control": lambda circuit: circuit.cx(3, 2, ctrl_state=0),
            "measure": lambda circuit: circuit.measure(0, 0),
            "reset": lambda circuit: circuit.reset(1),
            "barrier": lambda circuit: circuit.barrier(2),
            "delay": lambda circuit: circuit.delay(10, 0),
            "control flow": control_flow,
            "custom gate named as a diagonal gate": lambda circuit: circuit.append(
                opaque.to_gate(), [2]
            ),
        }
        for name, operation in operations.items():
            with self.subTest(operation=name):
                circuit = QuantumCircuit(4, 1)
                circuit.ccx(0, 1, 2)
                operation(circuit)
                circuit.ccx(0, 1, 2)
                self.assert_unchanged(circuit)

    def test_hadamard_on_external_control(self):
        """A Hadamard gate on an external CX control prevents a rewrite."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.cx(3, 2)
        circuit.h(3)
        circuit.cx(3, 2)
        circuit.ccx(0, 1, 2)
        self.assert_unchanged(circuit)

    def test_external_measurement_feeds_back(self):
        """A classical dependency prevents postponing the measurement."""
        circuit = QuantumCircuit(5, 1)
        circuit.ccx(0, 1, 2)
        circuit.cx(3, 2)
        circuit.measure(3, 0)
        with circuit.if_test((circuit.clbits[0], True)):
            circuit.x(4)
        circuit.cx(4, 2)
        circuit.ccx(0, 1, 2)
        self.assert_unchanged(circuit)

    def test_different_toffoli_gates(self):
        """Toffoli gates with another target or another control do not pair."""
        for second in ((0, 1, 3), (0, 3, 2), (0, 2, 1)):
            with self.subTest(second=second):
                circuit = QuantumCircuit(4)
                circuit.ccx(0, 1, 2)
                circuit.t(2)
                circuit.ccx(*second)
                self.assert_unchanged(circuit)

    def test_open_control_toffoli_gates(self):
        """Toffoli gates with an open control are neither paired nor allowed in a gap."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.ccx(0, 1, 2, ctrl_state=1)
        circuit.t(2)
        circuit.ccx(0, 1, 2, ctrl_state=1)
        circuit.ccx(0, 1, 2)
        self.assert_unchanged(circuit)

    def test_custom_gate_named_ccx(self):
        """Only standard CCX gates can form a pair."""
        for width in (1, 3):
            with self.subTest(width=width):
                custom = QuantumCircuit(width, name="ccx")
                custom.h(0)
                circuit = QuantumCircuit(3)
                circuit.ccx(0, 1, 2)
                circuit.append(custom.to_gate(), range(width))
                circuit.ccx(0, 1, 2)
                self.assert_unchanged(circuit)

    def test_control_flow_body(self):
        """The pass preserves the control-flow body and its reference count."""
        circuit = QuantumCircuit(4, 1)
        expected = QuantumCircuit(4, 1)
        circuit.ccx(0, 1, 2)
        circuit.cx(3, 2)
        circuit.ccx(0, 1, 2)
        expected.cx(3, 2)
        for each in (circuit, expected):
            with each.if_test((each.clbits[0], True)):
                each.h(3)
                each.h(3)
                each.ccx(0, 1, 2)
                each.cx(3, 2)
                each.ccx(0, 1, 2)
        dag = OptimizeToffoliPairs().run(circuit_to_dag(circuit))
        self.assertEqual(dag, circuit_to_dag(expected))
        dag.remove_op_node(dag.control_flow_op_nodes()[0])
        self.assertEqual(dag.num_blocks(), 0)

    # Several pairs.

    def test_older_toffoli_gate_is_tried(self):
        """A match can skip the nearest candidate."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.cx(2, 3)
        circuit.ccx(0, 1, 2)
        circuit.cx(2, 3)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(4)
        expected.cx(2, 3)
        expected.ccx(0, 1, 2)
        expected.cx(2, 3)
        self.assert_rewritten(circuit, expected)

    def test_later_pair_sees_earlier_rewrite(self):
        """An earlier cancellation exposes another pair."""
        circuit = QuantumCircuit(4)
        for _ in range(3):
            circuit.ccx(0, 1, 2)
            circuit.ccx(3, 1, 0)

        # The first and the last ``ccx(0, 1, 2)`` are removed.  Only then are the last two
        # ``ccx(3, 1, 0)`` adjacent and removed as well.
        expected = QuantumCircuit(4)
        expected.ccx(3, 1, 0)
        expected.ccx(0, 1, 2)
        self.assert_rewritten(circuit, expected)

    def test_matched_toffoli_gate_is_not_reused(self):
        """Each Toffoli gate takes part in at most one rewrite."""
        circuit = QuantumCircuit(4)
        for _ in range(3):
            circuit.ccx(0, 1, 2)
            circuit.cx(3, 2)

        expected = QuantumCircuit(4)
        expected.cx(3, 2)
        expected.cx(3, 2)
        expected.ccx(0, 1, 2)
        expected.cx(3, 2)
        self.assert_rewritten(circuit, expected)

    def test_inner_cx_drops_shared_control(self):
        """The inner replacement acts only on qubits outside the outer pair."""
        circuit = QuantumCircuit(5)
        circuit.ccx(0, 1, 2)
        circuit.ccx(0, 3, 4)
        circuit.x(0)
        circuit.ccx(0, 3, 4)
        circuit.x(0)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(5)
        expected.x(0)
        expected.cx(3, 4)
        expected.x(0)
        self.assert_rewritten(circuit, expected, max_qubits=3)

    def test_circuit_data_is_kept(self):
        """The pass preserves registers, global phase, metadata, and other operations."""
        registers = [QuantumRegister(2, "a"), QuantumRegister(3, "b"), ClassicalRegister(2, "c")]
        circuit = QuantumCircuit(*registers, global_phase=0.5, metadata={"key": "value"})
        circuit.h(4)
        circuit.ccx(0, 1, 2)
        circuit.cx(3, 2)
        circuit.ccx(0, 1, 2)
        circuit.measure([2, 4], [0, 1])

        expected = QuantumCircuit(*registers, global_phase=0.5, metadata={"key": "value"})
        expected.h(4)
        expected.cx(3, 2)
        expected.measure([2, 4], [0, 1])
        result = OptimizeToffoliPairs()(circuit)
        self.assertEqual(result, expected)
        self.assertEqual(result.metadata, circuit.metadata)

    # Limits of the search.

    def test_negative_limit(self):
        """Reject negative search limits when the pass is constructed."""
        for name in ("max_gap", "max_candidates", "max_qubits"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                OptimizeToffoliPairs(**{name: -1})

    def test_limits_exclude_all_pairs(self):
        """A match needs at least one candidate and three qubits."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.ccx(0, 1, 2)
        self.assert_unchanged(circuit, max_candidates=0)
        self.assert_unchanged(circuit, max_qubits=2)

    def test_gap_size_limit(self):
        """Only operations on the pair's dependencies count toward the gap limit."""
        circuit = QuantumCircuit(5)
        circuit.ccx(0, 1, 2)
        circuit.h(3)
        circuit.t(3)
        circuit.cx(4, 2)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(5)
        expected.h(3)
        expected.t(3)
        expected.cx(4, 2)
        self.assert_unchanged(circuit, max_gap=0)
        self.assert_rewritten(circuit, expected, max_gap=1)

    def test_candidate_limit(self):
        """Only the most recent unmatched Toffoli gates are tried as partners."""
        circuit = QuantumCircuit(5)
        circuit.ccx(0, 1, 2)
        circuit.cx(3, 0)
        circuit.ccx(0, 1, 2)
        circuit.cx(4, 0)
        circuit.ccx(0, 1, 2)
        circuit.cx(4, 0)
        circuit.cx(3, 0)
        circuit.ccx(0, 1, 2)
        # Only the first Toffoli gate sees the same control values as the last one.
        self.assert_unchanged(circuit, max_candidates=2)
        result = OptimizeToffoliPairs(max_candidates=3)(circuit)
        self.assertEqual(result.count_ops()["ccx"], 2)
        self.assertEqual(Operator(result), Operator(circuit))

    def test_qubit_limit(self):
        """The pair and the controls of all three intervening gates span seven qubits."""
        circuit = QuantumCircuit(7)
        expected = QuantumCircuit(7)
        circuit.ccx(0, 1, 2)
        for each in (circuit, expected):
            each.ccx(5, 6, 2)
            each.ccx(4, 5, 2)
            each.ccx(3, 4, 2)
        circuit.ccx(0, 1, 2)
        self.assert_unchanged(circuit, max_qubits=6)
        self.assert_rewritten(circuit, expected, max_qubits=7)

    def test_seventh_qubit_changes_control(self):
        """The pair cancels for inputs with qubit 6 set to 0, but fails for some other inputs."""
        circuit = QuantumCircuit(7)
        circuit.ccx(0, 1, 2)
        circuit.ccx(3, 4, 2)
        circuit.ccx(4, 5, 2)
        circuit.ccx(5, 6, 0)
        circuit.ccx(0, 1, 2)
        self.assert_unchanged(circuit)

    # Whole circuits.

    def test_random_circuits(self):
        """The pass preserves the unitary of random circuits."""
        gates = [("x", 1), ("cx", 2), ("ccx", 3), ("t", 1), ("cz", 2), ("rccx", 3), ("h", 1)]
        for seed in range(200):
            rng = random.Random(seed)
            circuit = QuantumCircuit(5)
            toffoli_qubits = rng.sample(range(5), 3)
            for _ in range(rng.randint(5, 25)):
                if rng.random() < 0.3:
                    circuit.ccx(*toffoli_qubits)
                else:
                    name, num_qubits = rng.choice(gates)
                    getattr(circuit, name)(*rng.sample(range(5), num_qubits))
            for basis_gates in (None, ["ccx", "cx"]):
                with self.subTest(seed=seed, basis_gates=basis_gates):
                    result = OptimizeToffoliPairs(basis_gates=basis_gates)(circuit)
                    self.assertEqual(Operator(result), Operator(circuit))

    def test_preset_pass_manager(self):
        """The pass reduces the CX count when it is added to a preset pass manager."""
        # A four-controlled X gate that computes and uncomputes two ancilla qubits.
        circuit = QuantumCircuit(7)
        circuit.ccx(0, 1, 4)
        circuit.ccx(2, 4, 5)
        circuit.ccx(3, 5, 6)
        circuit.ccx(2, 4, 5)
        circuit.ccx(0, 1, 4)
        # The pass manager for a Clifford+T basis has no ``pre_init`` stage.
        for basis_gates in (["cx", "rz", "sx", "x"], ["cx", "h", "t", "tdg"]):
            with self.subTest(basis_gates=basis_gates):
                default = generate_preset_pass_manager(
                    optimization_level=2, basis_gates=basis_gates
                )
                optimized = generate_preset_pass_manager(
                    optimization_level=2, basis_gates=basis_gates
                )
                if optimized.pre_init is None:
                    optimized.pre_init = PassManager()
                optimized.pre_init.append(OptimizeToffoliPairs(basis_gates=basis_gates))

                result = optimized.run(circuit)
                self.assertLess(result.count_ops()["cx"], default.run(circuit).count_ops()["cx"])
                self.assertTrue(Operator(result).equiv(circuit))


if __name__ == "__main__":
    unittest.main()
