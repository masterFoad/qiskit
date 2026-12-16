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

"""Tests for the PropagateResetValues pass."""

import random

from ddt import data, ddt, unpack

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit import Gate, Measure, Parameter, Reset
from qiskit.circuit.library import CCXGate, CXGate, HGate, U1Gate, XGate
from qiskit.converters import circuit_to_dag
from qiskit.providers.basic_provider import BasicSimulator
from qiskit.quantum_info import SuperOp
from qiskit.transpiler import PassManager, Target, generate_preset_pass_manager
from qiskit.transpiler.passes import ContainsInstruction, PropagateResetValues
from test import QiskitTestCase, combine


@ddt
class TestPropagateResetValues(QiskitTestCase):
    """Simplifications based on explicit resets."""

    def test_no_reset(self):
        """Leave gates on unknown inputs alone."""
        circuit = QuantumCircuit(3)
        circuit.x(0)
        circuit.cx(0, 1)
        circuit.ccx(0, 1, 2)
        dag = circuit_to_dag(circuit)
        self.assertIs(PropagateResetValues().run(dag), dag)
        self.assertEqual(dag, circuit_to_dag(circuit))

    def test_repeated_resets_and_runs(self):
        """A reset overwrites a known one. Values do not persist between runs."""
        optimizer = PropagateResetValues()
        circuit = QuantumCircuit(3)
        circuit.reset(0)
        circuit.x(0)
        circuit.cx(0, 1)
        circuit.reset(0)
        circuit.cx(0, 2)
        expected = QuantumCircuit(3)
        expected.reset(0)
        expected.x([0, 1])
        expected.reset(0)
        self.assertEqual(optimizer(circuit), expected)

        other = QuantumCircuit(3)
        other.reset(2)
        other.cx(0, 1)
        self.assertEqual(optimizer(other), other)

    @data(0, 1)
    def test_one_known_control(self, control):
        """Delete a CCX for a zero control and drop a one control in either position."""
        circuit = QuantumCircuit(3)
        circuit.reset(control)
        circuit.ccx(0, 1, 2)
        circuit.x(control)
        circuit.ccx(0, 1, 2)
        expected = QuantumCircuit(3)
        expected.reset(control)
        expected.x(control)
        expected.cx(1 - control, 2)
        self.assertEqual(PropagateResetValues()(circuit), expected)

    def test_chain(self):
        """Use the updated target as a control after each rewrite."""
        circuit = QuantumCircuit(4)
        circuit.reset([0, 1, 2])
        circuit.x(0)
        circuit.ccx(0, 2, 1)  # A zero control leaves qubit 1 at zero.
        circuit.cx(0, 1)
        circuit.ccx(0, 1, 2)
        circuit.ccx(3, 2, 0)
        circuit.cx(0, 1)  # Qubit 0 now depends on qubit 3.
        expected = QuantumCircuit(4)
        expected.reset([0, 1, 2])
        expected.x([0, 1, 2])
        expected.cx(3, 0)
        expected.cx(0, 1)
        self.assertEqual(PropagateResetValues()(circuit), expected)

    @data(CXGate(), CCXGate())
    def test_unknown_controls(self, gate):
        """Forget a known target when all controls are unknown."""
        target = gate.num_qubits - 1
        circuit = QuantumCircuit(gate.num_qubits)
        circuit.reset(target)
        circuit.x(0)
        circuit.append(gate, circuit.qubits)
        circuit.cx(target, 0)
        self.assertEqual(PropagateResetValues()(circuit), circuit)

    def test_diagonal_gates(self):
        """Keep the known value through single-qubit diagonal gates with symbolic angles."""
        theta = Parameter("theta")
        circuit = QuantumCircuit(2)
        circuit.reset(1)
        circuit.id(1)
        circuit.z(1)
        circuit.s(1)
        circuit.sdg(1)
        circuit.t(1)
        circuit.tdg(1)
        circuit.p(theta, 1)
        circuit.append(U1Gate(theta), [1])
        circuit.rz(theta, 1)
        expected = circuit.copy()
        circuit.cx(1, 0)
        self.assertEqual(PropagateResetValues()(circuit), expected)

    @data(None, "label")
    def test_measurements(self, label):
        """Preserve a known bit through measurement and leave an unknown outcome unknown."""
        circuit = QuantumCircuit(
            QuantumRegister(1, "a"),
            QuantumRegister(2, "b"),
            ClassicalRegister(3, "out"),
            metadata={"key": "value"},
            global_phase=0.25,
        )
        circuit.append(Reset(label=label), [0])
        circuit.x(0)
        circuit.append(Measure(label=label), [0], [2])
        circuit.measure(1, 0)
        expected = circuit.copy()
        circuit.cx(0, 2)
        expected.x(2)
        for current in (circuit, expected):
            current.cx(1, 2)
            current.measure(2, 1)
        result = PropagateResetValues()(circuit)
        self.assertEqual(result, expected)
        self.assertEqual(result.metadata, circuit.metadata)
        self.assertEqual(result.global_phase, circuit.global_phase)
        self.assertEqual(result.qregs, circuit.qregs)
        self.assertEqual(result.cregs, circuit.cregs)
        counts = BasicSimulator().run([circuit, result], shots=4).result().get_counts()
        self.assertEqual(counts, [{"110": 4}, {"110": 4}])

    @data(
        HGate(),
        CXGate(ctrl_state=0),
        CCXGate(ctrl_state=2),
        Gate("reset", 1, []),
        Gate("measure", 1, []),
        Gate("cx", 2, []),
        Gate("z", 1, []),
    )
    def test_unsupported_operation(self, operation):
        """Forget values on the operands of unsupported gates, even with familiar names."""
        circuit = QuantumCircuit(3)
        circuit.reset(0)
        circuit.append(operation, range(operation.num_qubits))
        circuit.cx(0, 1)
        self.assertEqual(PropagateResetValues()(circuit), circuit)

    @data(0, 1, 7)
    def test_barrier(self, qubit):
        """A barrier blocks propagation only on its own wires."""
        circuit = QuantumCircuit(8)
        circuit.reset(0)
        circuit.barrier(qubit)
        expected = circuit.copy()
        circuit.ccx(5, 0, 6)
        if qubit == 0:
            expected.ccx(5, 0, 6)
        self.assertEqual(PropagateResetValues()(circuit), expected)

    def test_control_flow_and_definitions(self):
        """Leave nested resets alone and forget values only on the affected wires."""
        body = QuantumCircuit(2)
        body.reset(0)
        body.cx(0, 1)
        circuit = QuantumCircuit(4, 1)
        circuit.reset([0, 1, 2])
        circuit.if_test((circuit.clbits[0], True), body, [0, 3], [])
        circuit.append(body.to_instruction(), [1, 3])
        circuit.cx(0, 3)
        circuit.cx(1, 3)
        expected = circuit.copy()
        circuit.cx(2, 3)
        self.assertEqual(PropagateResetValues()(circuit), expected)

    @data([], ["x", "cx"], ["u", "cz"])
    def test_supported_replacements(self, basis):
        """Accept native and translatable gates and give the target precedence."""
        circuit = QuantumCircuit(3)
        circuit.reset(0)
        circuit.x(0)
        expected = circuit.copy()
        circuit.ccx(0, 1, 2)
        circuit.cx(0, 1)
        expected.cx(1, 2)
        expected.x(1)
        self.assertEqual(PropagateResetValues(basis_gates=basis)(circuit), expected)
        target = Target.from_configuration(basis)
        self.assertEqual(PropagateResetValues(basis_gates=["z"], target=target)(circuit), expected)

    def test_unavailable_x(self):
        """Keep a CX that flips a known target and delete the next CX."""
        circuit = QuantumCircuit(2)
        circuit.reset([0, 1])
        circuit.x([0, 1])
        circuit.cx(0, 1)
        expected = circuit.copy()
        circuit.cx(1, 0)
        self.assertEqual(PropagateResetValues(basis_gates=["cx"])(circuit), expected)

    def test_unavailable_cx(self):
        """Keep a CCX that would need CX and forget its known target."""
        circuit = QuantumCircuit(3)
        circuit.reset([0, 2])
        circuit.x(0)
        circuit.ccx(1, 0, 2)
        circuit.cx(2, 1)
        target = Target.from_configuration(["x", "ccx"])
        optimizer = PropagateResetValues(basis_gates=["cx"], target=target)
        self.assertEqual(optimizer(circuit), circuit)

    def test_channel_equivalence(self):
        """Compare quantum channels after resetting a potentially entangled qubit."""
        rng = random.Random(321)
        gates = [Reset(), HGate(), XGate(), CXGate(), CCXGate()]
        for _ in range(12):
            circuit = QuantumCircuit(3)
            circuit.h(0)
            circuit.cx(0, 1)
            circuit.reset(0)
            circuit.x(0)
            circuit.ccx(0, 1, 2)
            for _ in range(12):
                gate = rng.choice(gates)
                circuit.append(gate, rng.sample(range(3), gate.num_qubits))
            result = PropagateResetValues()(circuit)
            self.assertEqual(SuperOp(result), SuperOp(circuit))

    @combine(level=range(4), initially_zero=[False, True])
    def test_opt_in(self, level, initially_zero):
        """Check that the default pipelines never run the pass."""
        circuit = QuantumCircuit(3)
        circuit.reset(0)
        circuit.ccx(0, 1, 2)
        options = {
            "optimization_level": level,
            "basis_gates": ["rz", "sx", "x", "cx"],
            "qubits_initially_zero": initially_zero,
        }
        calls = []

        def callback(pass_, **_):
            calls.append(type(pass_))

        transpile(circuit, callback=callback, **options)
        generate_preset_pass_manager(**options).run(circuit, callback=callback)
        self.assertNotIn(PropagateResetValues, calls)

    @data((["rz", "sx", "x", "cx"], True), (["cx", "h", "t", "tdg"], False))
    @unpack
    def test_pre_init(self, basis, has_checks):
        """Run the pass after the preset checks and before decomposition."""
        circuit = QuantumCircuit(3)
        circuit.reset(0)
        circuit.x(0)
        expected = circuit.copy()
        expected.cx(1, 2)
        circuit.ccx(0, 1, 2)
        pm = generate_preset_pass_manager(
            optimization_level=2, basis_gates=basis, qubits_initially_zero=False
        )
        self.assertEqual(pm.pre_init is not None, has_checks)
        if pm.pre_init is None:
            pm.pre_init = PassManager()
        pm.pre_init.append(PropagateResetValues(basis_gates=basis))
        calls = []

        def callback(pass_, dag, **_):
            calls.append(type(pass_))
            if isinstance(pass_, PropagateResetValues):
                self.assertEqual(dag, circuit_to_dag(expected))

        pm.run(circuit, callback=callback)
        self.assertEqual(calls.count(PropagateResetValues), 1)
        if has_checks:
            self.assertLess(calls.index(ContainsInstruction), calls.index(PropagateResetValues))
