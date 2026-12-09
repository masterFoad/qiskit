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

"""Tests for OptimizeToffoliPairs in the preset pass manager."""

import unittest
from unittest.mock import patch
from test import QiskitTestCase

import numpy as np

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit import ControlledGate, Gate, Parameter, Reset
from qiskit.circuit import library as gates
from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary as sel
from qiskit.circuit.library import (
    CCXGate,
    HGate,
    XGate,
    CXGate,
    RZGate,
    HalfAdderGate,
    FullAdderGate,
    UnitaryGate,
    Isometry,
)
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import Operator, SuperOp
from qiskit.transpiler import PassManager, Target, PassManagerConfig
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit.transpiler.preset_passmanagers._ccx_pair_optimization import OptimizeToffoliPairs
from qiskit.transpiler.preset_passmanagers import _ccx_pair_optimization as pair_module
from qiskit.transpiler.passes.synthesis.high_level_synthesis import HLSConfig
from qiskit.transpiler.passes.synthesis.plugin import HighLevelSynthesisPlugin
from qiskit.transpiler.preset_passmanagers.builtin_plugins import DefaultInitPassManager


def _target(basis_gates=("cx", "rz", "sx", "x")):
    """Build an explicit target with globally supported basis gates."""
    return Target.from_configuration(basis_gates=list(basis_gates))


class _NonstandardH(HGate):
    """A custom H subclass whose actual action is X."""

    _standard_gate = None

    @property
    def base_class(self):
        """Retain custom semantics when converting to a DAG."""
        return type(self)

    def to_matrix(self):
        return XGate().to_matrix()

    def _define(self):
        definition = QuantumCircuit(1)
        definition.x(0)
        self.definition = definition


class _NonstandardX(XGate):
    """A custom X subclass whose actual action is H."""

    _standard_gate = None

    @property
    def base_class(self):
        """Retain custom semantics when converting to a DAG."""
        return type(self)

    def to_matrix(self):
        return HGate().to_matrix()

    def _define(self):
        definition = QuantumCircuit(1)
        definition.h(0)
        self.definition = definition


def _assert_reset_equivalent(before, after):
    """Compare complete reset channels, including off-diagonal input operators."""
    np.testing.assert_allclose(
        SuperOp(before).data,
        SuperOp(after).data,
        atol=1e-12,
        rtol=0,
    )


class TestOptimizeToffoliPairs(QiskitTestCase):
    """Check circuits without eligible closed-control CCX pairs."""

    def test_empty_circuits(self):
        """Empty circuits retain all quantum and classical registers."""
        for circuit in (QuantumCircuit(), QuantumCircuit(3, 1)):
            with self.subTest(qubits=circuit.num_qubits):
                self.assertEqual(PassManager(OptimizeToffoliPairs()).run(circuit), circuit)

    def test_unpaired_or_open_control_ccx(self):
        """Single and open-control CCX operations do not form eligible pairs."""
        for count, control_state in ((1, 3), (2, 0), (2, 1), (2, 2)):
            with self.subTest(count=count, control_state=control_state):
                circuit = QuantumCircuit(3)
                for _ in range(count):
                    circuit.append(CCXGate(ctrl_state=control_state), range(3))
                self.assertEqual(PassManager(OptimizeToffoliPairs()).run(circuit), circuit)


class TestToffoliPhasePairs(QiskitTestCase):
    """Exercise gate-wise and collective exact relative-phase pairing."""

    def test_relative_diagonal_gap(self):
        """A diagonal gap allows an exact RCCX pair replacement."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.rz(0.371, 2)
        circuit.ccx(0, 1, 2)
        result = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
        expected = QuantumCircuit(3)
        expected.rccx(0, 1, 2)
        expected.rz(0.371, 2)
        expected.rccx(0, 1, 2)
        self.assertEqual(circuit_to_dag(result), circuit_to_dag(expected))
        self.assertEqual(Operator(circuit), Operator(result))

    def test_relative_collective_cone(self):
        """Two control flips jointly preserve the relative-phase diagonal."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.x(0)
        circuit.cx(0, 3)
        circuit.x(0)
        circuit.p(0.37, 2)
        circuit.ccx(0, 1, 2)
        result = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
        self.assertNotIn("ccx", result.count_ops())
        self.assertEqual(result.count_ops().get("rccx"), 2)
        self.assertEqual(Operator(circuit), Operator(result))

    def test_relative_swapped_controls(self):
        """CCX signatures treat the two closed controls symmetrically."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.cx(0, 3)
        circuit.p(0.37, 2)
        circuit.ccx(1, 0, 2)
        result = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
        self.assertNotIn("ccx", result.count_ops())
        self.assertEqual(result.count_ops().get("rccx"), 2)
        self.assertEqual(Operator(circuit), Operator(result))

    def test_relative_symbolic_diagonal(self):
        """An unbound diagonal phase remains exact for every bound value."""
        angle = Parameter("angle")
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.p(angle, 2)
        circuit.ccx(0, 1, 2)
        result = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
        self.assertEqual(result.parameters, circuit.parameters)
        self.assertNotIn("ccx", result.count_ops())
        for value in (-0.4, 0, 0.37, np.pi):
            with self.subTest(value=value):
                self.assertEqual(
                    Operator(circuit.assign_parameters({angle: value})),
                    Operator(result.assign_parameters({angle: value})),
                )

    def test_relative_h_pair_on_control(self):
        """A standard Hadamard pair on a control does not prevent replacement."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.h(0)
        circuit.h(0)
        circuit.ccx(0, 1, 2)
        result = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
        self.assertNotIn("ccx", result.count_ops())
        self.assertEqual(result.count_ops().get("h", 0), 0)
        self.assertEqual(Operator(circuit), Operator(result))

    def test_relative_custom_h_is_not_standard_h(self):
        """Custom HGate semantics prevent cancellation as a standard Hadamard pair."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.append(_NonstandardH(), [0])
        circuit.h(0)
        circuit.ccx(0, 1, 2)
        result = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
        self.assertEqual(result, circuit)
        self.assertEqual(Operator(circuit), Operator(result))

    def test_relative_custom_x_is_not_standard_x(self):
        """A subclass with different semantics is not a standard XGate."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.append(_NonstandardX(), [0])
        circuit.ccx(0, 1, 2)
        self.assertEqual(
            PassManager(OptimizeToffoliPairs(target=_target())).run(circuit),
            circuit,
        )

    def test_relative_custom_name_collision(self):
        """Distinct definitions with one name cannot share semantic metadata."""
        diagonal = QuantumCircuit(1, name="collision")
        diagonal.z(0)
        changing = QuantumCircuit(1, name="collision")
        changing.x(0)
        circuit = QuantumCircuit(3)
        circuit.append(diagonal.to_gate(), [0])
        circuit.ccx(0, 1, 2)
        circuit.append(changing.to_gate(), [0])
        circuit.ccx(0, 1, 2)
        result = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
        self.assertEqual(result, circuit)
        self.assertEqual(Operator(circuit), Operator(result))

    def test_relative_custom_barrier_name(self):
        """A unitary gate called barrier is not a compiler directive."""
        definition = QuantumCircuit(1, name="barrier")
        definition.x(0)
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.append(definition.to_gate(), [0])
        circuit.ccx(0, 1, 2)
        self.assertEqual(
            PassManager(OptimizeToffoliPairs(target=_target())).run(circuit),
            circuit,
        )

    def test_relative_renamed_standard_gate(self):
        """Renaming a concrete X to z retains the exact control-flip correction."""
        gate = XGate().to_mutable()
        gate.name = "z"
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.append(gate, [0])
        circuit.ccx(0, 1, 2)
        expected = QuantumCircuit(3)
        expected.append(gate, [0])
        expected.cx(1, 2)
        result = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
        self.assertEqual(result, expected)
        np.testing.assert_allclose(
            Operator(result).data, Operator(circuit).data, atol=1e-12, rtol=0
        )

    def test_relative_tiny_nonmonomial_no_op(self):
        """A small rotation is not an exact basis-state permutation."""
        definition = QuantumCircuit(1, name="tiny_rotation")
        definition.rx(1e-13, 0)
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.append(definition.to_gate(), [0])
        circuit.ccx(0, 1, 2)
        self.assertEqual(
            PassManager(OptimizeToffoliPairs(target=_target())).run(circuit),
            circuit,
        )

    def test_relative_window_boundary(self):
        """The configured window rejects a gap longer than its limit."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.x(0)
        circuit.x(0)
        circuit.ccx(0, 1, 2)
        with patch.dict(pair_module._CONFIG, window=1):
            self.assertEqual(
                PassManager(OptimizeToffoliPairs(hls_config=HLSConfig())).run(circuit), circuit
            )

    def test_relative_cone_cap_boundary(self):
        """Collective commutation checks reject support exceeding the cone cap."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.x(0)
        circuit.cx(0, 3)
        circuit.x(0)
        circuit.ccx(0, 1, 2)
        with patch.dict(pair_module._CONFIG, max_cone=3):
            self.assertEqual(
                PassManager(OptimizeToffoliPairs(target=_target(["cx"]))).run(circuit), circuit
            )


class TestToffoliClassicalCancellation(QiskitTestCase):
    """Exercise exact phase-free CCX pair cancellation."""

    def test_cancel_classical_cancellation(self):
        """A phase-free gap commuting with CCX permits deleting both CCXs."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.cx(3, 2)
        circuit.ccx(0, 1, 2)
        result = PassManager(OptimizeToffoliPairs(basis_gates=["cx", "rz", "sx", "x"])).run(circuit)
        expected = QuantumCircuit(4)
        expected.cx(3, 2)
        self.assertEqual(result, expected)
        self.assertEqual(Operator(circuit), Operator(result))

    def test_cancel_tiny_target_phase_not_cancelled(self):
        """A nonzero target phase prevents exact CCX cancellation."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.p(1e-6, 2)
        circuit.ccx(0, 1, 2)
        result = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
        self.assertEqual(result.count_ops().get("p", 0), 1)
        self.assertEqual(result.count_ops().get("rccx", 0), 2)
        self.assertEqual(Operator(circuit), Operator(result))

    def test_cancel_symbolic_phase_not_cancelled(self):
        """An unbound target phase prevents exact CCX cancellation."""
        angle = Parameter("angle")
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.p(angle, 2)
        circuit.ccx(0, 1, 2)
        result = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
        self.assertEqual(result.parameters, circuit.parameters)
        self.assertEqual(result.count_ops().get("rccx", 0), 2)
        self.assertEqual(
            Operator(circuit.assign_parameters({angle: 0.29})),
            Operator(result.assign_parameters({angle: 0.29})),
        )

    def test_cancel_noncommuting_control_flip(self):
        """A control flip between CCXs leaves one exact CX correction."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.x(0)
        circuit.ccx(0, 1, 2)
        expected = QuantumCircuit(3)
        expected.x(0)
        expected.cx(1, 2)
        result = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
        self.assertEqual(result, expected)
        np.testing.assert_allclose(
            Operator(result).data, Operator(circuit).data, atol=1e-12, rtol=0
        )


class TestToffoliBooleanCorrection(QiskitTestCase):
    """Check exact CX corrections and unsupported whole-gap transformations."""

    @staticmethod
    def _assert_exact(before, after):
        """Compare complete operators without global-phase alignment."""
        np.testing.assert_allclose(Operator(before).data, Operator(after).data, atol=1e-12, rtol=0)

    def test_either_control_and_relabelled_endpoints(self):
        """Flipping either control places the correction on the other physical wire."""
        for wires in ((0, 1, 2), (4, 1, 3), (2, 0, 4)):
            for flipped in (0, 1):
                circuit = QuantumCircuit(5, global_phase=0.31)
                circuit.ccx(*wires)
                circuit.x(wires[flipped])
                circuit.ccx(wires[1], wires[0], wires[2])
                expected = QuantumCircuit(5, global_phase=circuit.global_phase)
                expected.x(wires[flipped])
                expected.cx(wires[1 - flipped], wires[2])
                for options in (
                    {},
                    {"target": _target()},
                    {"basis_gates": ["cx", "rz", "sx", "x"]},
                ):
                    with self.subTest(wires=wires, flipped=flipped, options=options):
                        result = PassManager(OptimizeToffoliPairs(**options)).run(circuit)
                        self.assertEqual(result, expected)
                        self._assert_exact(circuit, result)

    def test_long_gap_correction_uses_physical_endpoint_wires(self):
        """A gap outside the canonical cache retains relabelled CX placement."""
        for wires in ((4, 1, 3), (2, 0, 4)):
            for flipped in (0, 1):
                circuit = QuantumCircuit(5, global_phase=-0.31)
                circuit.ccx(*wires)
                for _ in range(17):
                    circuit.x(wires[flipped])
                circuit.ccx(wires[1], wires[0], wires[2])
                expected = QuantumCircuit(5, global_phase=circuit.global_phase)
                for _ in range(17):
                    expected.x(wires[flipped])
                expected.cx(wires[1 - flipped], wires[2])
                with self.subTest(wires=wires, flipped=flipped):
                    # Isolate the long-gap proof from the independent cancellation round.
                    result = PassManager(
                        OptimizeToffoliPairs(relative_phase=False, hls_config=HLSConfig())
                    ).run(circuit)
                    self.assertEqual(result, expected)
                    self._assert_exact(circuit, result)

    def test_control_export_and_target_flip_preserve_correction(self):
        """Exported controls and independent target flips retain exact correction."""
        circuit = QuantumCircuit(4, global_phase=-0.17)
        circuit.ccx(0, 1, 2)
        circuit.cx(0, 3)
        circuit.x(0)
        circuit.x(2)
        circuit.ccx(1, 0, 2)
        expected = QuantumCircuit(4, global_phase=circuit.global_phase)
        expected.cx(0, 3)
        expected.x(0)
        expected.x(2)
        expected.cx(1, 2)
        result = PassManager(OptimizeToffoliPairs(relative_phase=False)).run(circuit)
        self.assertEqual(result, expected)
        self._assert_exact(circuit, result)

    def test_interleaved_windows_preserve_physical_corrections(self):
        """Independent interleaved pairs keep their own physical endpoint wires."""
        circuit = QuantumCircuit(6, global_phase=0.13)
        circuit.ccx(4, 1, 3)
        circuit.ccx(0, 2, 5)
        circuit.x(4)
        circuit.x(2)
        circuit.ccx(2, 0, 5)
        circuit.ccx(1, 4, 3)
        expected = QuantumCircuit(6, global_phase=circuit.global_phase)
        expected.x(4)
        expected.x(2)
        expected.cx(0, 5)
        expected.cx(1, 3)
        result = PassManager(OptimizeToffoliPairs(relative_phase=False)).run(circuit)
        self.assertEqual(result, expected)
        self._assert_exact(circuit, result)

    def test_changed_control_from_external_wire_is_not_a_cx_correction(self):
        """An externally changed control does not imply a local CX correction."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.cx(3, 0)
        circuit.ccx(0, 1, 2)
        result = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
        self.assertEqual(result, circuit)
        self._assert_exact(circuit, result)

    def test_target_export_prevents_local_correction(self):
        """Exporting the target blocks a correction confined to the original wires."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.cx(2, 3)
        circuit.x(0)
        circuit.ccx(0, 1, 2)
        result = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
        self.assertEqual(result, circuit)
        self._assert_exact(circuit, result)

    def test_phased_gap_cannot_use_phase_free_correction(self):
        """A nonzero phase rejects the phase-free Boolean correction."""
        for angle in (1e-14, 0.37):
            circuit = QuantumCircuit(3)
            circuit.ccx(0, 1, 2)
            circuit.x(0)
            circuit.rz(angle, 2)
            circuit.ccx(0, 1, 2)
            with self.subTest(angle=angle):
                result = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
                self.assertEqual(result, circuit)
                self._assert_exact(circuit, result)

    def test_subnormal_phase_does_not_enable_phase_free_rewrites(self):
        """Subnormal phases are nonzero even if complex arithmetic rounds them."""
        angle = np.nextafter(0.0, 1.0)
        for gate, qubits in ((gates.RZGate(angle), (2,)), (gates.RZZGate(angle), (2, 3))):
            for control_flip in (False, True):
                circuit = QuantumCircuit(4)
                circuit.ccx(0, 1, 2)
                if control_flip:
                    circuit.x(0)
                circuit.append(gate, qubits)
                circuit.ccx(0, 1, 2)
                with self.subTest(gate=gate.name, control_flip=control_flip):
                    result = PassManager(OptimizeToffoliPairs(relative_phase=False)).run(circuit)
                    self.assertEqual(result, circuit)
                    self.assertEqual(result.count_ops().get("ccx"), 2)
                    self.assertNotIn("cx", result.count_ops())

    def test_phase_free_cache_distinguishes_extended_precision_nonzero(self):
        """Semantic cache collisions cannot erase a nonzero phase parameter."""
        tiny = np.nextafter(np.longdouble(0), np.longdouble(1))
        if tiny == 0 or float(tiny) != 0:
            self.skipTest("Extended precision is required for a numeric-key collision")
        for angles in ((0.0, tiny), (tiny, 0.0)):
            cache = {}
            for angle in angles:
                with self.subTest(angles=angles, angle=angle):
                    result = pair_module._propagate(
                        [(gates.RZGate(angle), (2,), ())],
                        (0, 1, 2),
                        skip_diag=False,
                        cap=12,
                        action_cache=cache,
                    )
                    if angle == 0:
                        self.assertIsNotNone(result)
                    else:
                        self.assertIsNone(result)

    def test_zero_angle_retains_phase_free_rewrites(self):
        """Exactly zero diagonal parameters admit the phase-free proof."""
        for gate, qubits in ((gates.RZGate(0.0), (2,)), (gates.RZZGate(0.0), (2, 3))):
            for control_flip in (False, True):
                circuit = QuantumCircuit(4, global_phase=0.19)
                circuit.ccx(0, 1, 2)
                expected = QuantumCircuit(4, global_phase=circuit.global_phase)
                if control_flip:
                    circuit.x(0)
                    expected.x(0)
                circuit.append(gate, qubits)
                expected.append(gate, qubits)
                circuit.ccx(0, 1, 2)
                if control_flip:
                    expected.cx(1, 2)
                with self.subTest(gate=gate.name, control_flip=control_flip):
                    result = PassManager(OptimizeToffoliPairs(relative_phase=False)).run(circuit)
                    self.assertEqual(result, expected)
                    self._assert_exact(circuit, result)

    def test_arbitrary_phase_retains_relative_phase_route(self):
        """Nonzero diagonal phases still permit the separate relative-phase proof."""
        for angle in (np.nextafter(0.0, 1.0), 0.37):
            for gate, qubits in ((gates.RZGate(angle), (2,)), (gates.RZZGate(angle), (2, 3))):
                circuit = QuantumCircuit(4, global_phase=-0.17)
                circuit.ccx(0, 1, 2)
                circuit.append(gate, qubits)
                circuit.ccx(0, 1, 2)
                expected = QuantumCircuit(4, global_phase=circuit.global_phase)
                expected.rccx(0, 1, 2)
                expected.append(gate, qubits)
                expected.rccx(0, 1, 2)
                with self.subTest(gate=gate.name, angle=angle):
                    result = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
                    self.assertEqual(result, expected)
                    self.assertEqual(result.count_ops(), {"rccx": 2, gate.name: 1})
                    self._assert_exact(circuit, result)

    def test_disjoint_phase_is_retained(self):
        """A phase outside the propagated support survives a CX correction."""
        circuit = QuantumCircuit(4, global_phase=0.23)
        circuit.ccx(0, 1, 2)
        circuit.rz(0.37, 3)
        circuit.x(0)
        circuit.ccx(0, 1, 2)
        expected = QuantumCircuit(4, global_phase=circuit.global_phase)
        expected.rz(0.37, 3)
        expected.x(0)
        expected.cx(1, 2)
        result = PassManager(OptimizeToffoliPairs(relative_phase=False)).run(circuit)
        self.assertEqual(result, expected)
        self._assert_exact(circuit, result)

    def test_custom_x_does_not_establish_standard_boolean_action(self):
        """A custom X subclass cannot provide the trusted Boolean action."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.append(_NonstandardX(), [0])
        circuit.ccx(0, 1, 2)
        result = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
        self.assertEqual(result, circuit)
        self._assert_exact(circuit, result)

    def test_correction_respects_basis_and_synthesis_ownership(self):
        """Correction endpoints and replacement gates respect synthesis boundaries."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.x(0)
        circuit.ccx(0, 1, 2)
        for options in (
            {"basis_gates": ["ccx", "x"]},
            {"target": _target(["ccx", "x"])},
            {"hls_config": HLSConfig(ccx=[])},
            {"hls_config": HLSConfig(cx=["default"])},
        ):
            with self.subTest(options=options):
                result = PassManager(OptimizeToffoliPairs(**options)).run(circuit)
                self.assertEqual(result, circuit)
                self._assert_exact(circuit, result)

    def test_rewritten_endpoint_is_not_reused(self):
        """A replaced endpoint cannot participate in a later CCX pair."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.x(0)
        circuit.ccx(0, 1, 2)
        circuit.ccx(0, 1, 2)
        expected = QuantumCircuit(3)
        expected.x(0)
        expected.cx(1, 2)
        expected.ccx(0, 1, 2)
        result = PassManager(
            OptimizeToffoliPairs(relative_phase=False, hls_config=HLSConfig())
        ).run(circuit)
        self.assertEqual(result, expected)
        self._assert_exact(circuit, result)

    def test_correction_does_not_construct_runtime_operators(self):
        """The shipping correction proof does not construct dense operators."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.x(0)
        circuit.ccx(0, 1, 2)
        with (
            patch.object(pair_module, "Operator", side_effect=AssertionError, create=True),
            patch("qiskit.quantum_info.Operator", side_effect=AssertionError),
        ):
            result = OptimizeToffoliPairs(relative_phase=False).run(circuit_to_dag(circuit))
        self.assertEqual(result.count_ops(), {"x": 1, "cx": 1})

    def test_small_phase_free_windows_preserve_full_operator(self):
        """Seeded permutation windows preserve the complete unitary and phase."""
        rng = np.random.default_rng(1234)
        for trial in range(32):
            for wires in ((0, 1, 2), (4, 2, 0)):
                circuit = QuantumCircuit(5, global_phase=0.19)
                circuit.ccx(*wires)
                for _ in range(int(rng.integers(1, 7))):
                    width = int(rng.integers(1, 4))
                    qubits = tuple(int(q) for q in rng.choice(5, width, replace=False))
                    circuit.append((XGate(), CXGate(), CCXGate())[width - 1], qubits)
                circuit.ccx(wires[1], wires[0], wires[2])
                with self.subTest(trial=trial, wires=wires):
                    result = PassManager(OptimizeToffoliPairs(relative_phase=False)).run(circuit)
                    self._assert_exact(circuit, result)
            circuit = QuantumCircuit(6, global_phase=-0.29)
            circuit.ccx(4, 1, 3)
            circuit.ccx(0, 2, 5)
            for _ in range(int(rng.integers(1, 7))):
                width = int(rng.integers(1, 4))
                qubits = tuple(int(q) for q in rng.choice(6, width, replace=False))
                circuit.append((XGate(), CXGate(), CCXGate())[width - 1], qubits)
            circuit.ccx(2, 0, 5)
            circuit.ccx(1, 4, 3)
            with self.subTest(trial=trial, interleaved=True):
                result = PassManager(OptimizeToffoliPairs(relative_phase=False)).run(circuit)
                self._assert_exact(circuit, result)


class TestToffoliResetFolding(QiskitTestCase):
    """Check complete channels for reset-established Toffoli simplifications."""

    def test_entangled_prefix_and_repeated_resets(self):
        """Mid-circuit resets retain discarded coherences and repeated-reset channels."""
        for repeat in (False, True):
            circuit = QuantumCircuit(3, global_phase=0.371)
            circuit.h(0)
            circuit.cx(0, 1)
            circuit.reset(0)
            circuit.ccx(0, 1, 2)
            if repeat:
                circuit.h(1)
                circuit.cx(1, 2)
                circuit.reset(1)
                circuit.x(1)
                circuit.ccx(0, 1, 2)
            with self.subTest(repeat=repeat):
                result = PassManager(OptimizeToffoliPairs()).run(circuit)
                self.assertNotIn("ccx", result.count_ops())
                _assert_reset_equivalent(circuit, result)

    def test_no_toffoli_presets_match_ordinary_pipeline(self):
        """Reset-only circuits preserve the ordinary init and preset outputs."""
        circuit = QuantumCircuit(2)
        circuit.h(0)
        circuit.h(0)
        circuit.reset(0)
        circuit.cx(0, 1)
        circuit.h(1)
        self.assertEqual(PassManager(OptimizeToffoliPairs()).run(circuit), circuit)
        for level in (2, 3):
            options = {"basis_gates": ["h", "x", "cx"], "seed_transpiler": 11}
            manager = generate_preset_pass_manager(level, **options)
            result = manager.run(circuit)
            with patch.object(OptimizeToffoliPairs, "run", side_effect=lambda dag: dag):
                ordinary = generate_preset_pass_manager(level, **options).run(circuit)
            with self.subTest(level=level):
                self.assertEqual(result, ordinary)
                _assert_reset_equivalent(circuit, result)

    def test_repeated_and_protected_reset_restrictions(self):
        """Repeated restrictions remain exact while synthesis and constant phases are retained."""
        for case in ("repeated", "owned", "symbolic", "phase", "long_prefix"):
            circuit = QuantumCircuit(3)
            circuit.reset(0)
            options = {}
            if case == "long_prefix":
                for _ in range(130):
                    circuit.id(0)
                expected = circuit.copy()
                circuit.cx(0, 1)
            elif case == "phase":
                circuit.reset([1, 2])
                circuit.x([0, 1, 2])
                circuit.ccz(0, 1, 2)
                expected = circuit.copy()
            else:
                circuit.x(0)
                if case == "repeated":
                    options["hls_config"] = HLSConfig()
                    expected = circuit.copy()
                    for _ in range(2):
                        circuit.ccx(0, 1, 2)
                        expected.cx(1, 2)
                elif case == "owned":
                    circuit.ccx(0, 1, 2)
                    expected = circuit.copy()
                    options["hls_config"] = HLSConfig(ccx=[])
                else:
                    circuit.cp(Parameter("angle"), 0, 1)
                    expected = circuit.copy()
                    options["basis_gates"] = ["cx"]
            with self.subTest(case=case):
                if "ccx" not in circuit.count_ops():
                    expected = circuit.copy()
                result = PassManager(OptimizeToffoliPairs(**options)).run(circuit)
                self.assertEqual(result, expected)
                if circuit.parameters:
                    circuit = circuit.assign_parameters({"angle": 0.371})
                    result = result.assign_parameters({"angle": 0.371})
                _assert_reset_equivalent(circuit, result)

    def test_reset_cx_control(self):
        """Reset folding leaves circuits without a Toffoli candidate unchanged."""
        for control in (0, 1):
            circuit = QuantumCircuit(2)
            circuit.reset(0)
            if control:
                circuit.x(0)
            circuit.cx(0, 1)
            with self.subTest(control=control):
                result = PassManager(OptimizeToffoliPairs()).run(circuit)
                self.assertEqual(result, circuit)
                _assert_reset_equivalent(circuit, result)

    def test_reset_ccx_zero_control(self):
        """A reset on either CCX control deletes the gate."""
        circuit = QuantumCircuit(3)
        circuit.reset(1)
        circuit.ccx(0, 1, 2)
        result = PassManager(OptimizeToffoliPairs()).run(circuit)
        self.assertNotIn("ccx", result.count_ops())
        _assert_reset_equivalent(circuit, result)

    def test_reset_ccx_one_control(self):
        """A known-one CCX control reduces the gate to CX."""
        circuit = QuantumCircuit(3)
        circuit.reset(0)
        circuit.x(0)
        circuit.ccx(0, 1, 2)
        result = PassManager(OptimizeToffoliPairs()).run(circuit)
        expected = QuantumCircuit(3)
        expected.reset(0)
        expected.x(0)
        expected.cx(1, 2)
        self.assertEqual(result, expected)
        _assert_reset_equivalent(circuit, result)

    def test_reset_diagonal_target(self):
        """A controlled phase alone stays outside Toffoli reset folding."""
        for target in (0, 1):
            circuit = QuantumCircuit(2)
            circuit.reset(1)
            if target:
                circuit.x(1)
            circuit.cp(0.31, 0, 1)
            with self.subTest(target=target):
                result = PassManager(OptimizeToffoliPairs()).run(circuit)
                self.assertEqual(result, circuit)
                _assert_reset_equivalent(circuit, result)

    def test_reset_symbolic_controlled_phase(self):
        """Symbolic phases preserve channels for zero and one controls."""
        angle = Parameter("angle")
        for control in (0, 1):
            circuit = QuantumCircuit(2)
            circuit.reset(0)
            if control:
                circuit.x(0)
            circuit.cp(angle, 0, 1)
            result = PassManager(OptimizeToffoliPairs()).run(circuit)
            if control:
                self.assertIn(angle, result.parameters)
            for value in (-0.3, 0, 0.4, np.pi):
                with self.subTest(control=control, value=value):
                    before = circuit.assign_parameters({angle: value})
                    after = result.assign_parameters({angle: value}, strict=False)
                    _assert_reset_equivalent(before, after)

    def test_reset_custom_controlled_metadata(self):
        """Custom ControlledGate metadata does not prove that controls are preserved."""
        definition = QuantumCircuit(2)
        definition.x(0)
        gate = ControlledGate(
            "spoof_cx", 2, [], num_ctrl_qubits=1, definition=definition, base_gate=XGate()
        )
        circuit = QuantumCircuit(3)
        circuit.reset(0)
        circuit.append(gate, [0, 1])
        circuit.cx(0, 2)
        result = PassManager(OptimizeToffoliPairs()).run(circuit)
        self.assertEqual(result, circuit)
        _assert_reset_equivalent(circuit, result)

    def test_unknown_control_values(self):
        """Fresh inputs, Hadamards and custom gates cannot establish known controls."""
        definition = QuantumCircuit(1, name="reset")
        definition.x(0)
        for prefix in ("fresh", "hadamard", "custom"):
            circuit = QuantumCircuit(2)
            if prefix != "fresh":
                circuit.reset(0)
            if prefix == "hadamard":
                circuit.h(0)
            elif prefix == "custom":
                circuit.append(definition.to_gate(), [0])
            circuit.cx(0, 1)
            with self.subTest(prefix=prefix):
                result = PassManager(OptimizeToffoliPairs()).run(circuit)
                self.assertEqual(result, circuit)
                _assert_reset_equivalent(circuit, result)

    def test_reset_multiple_resets(self):
        """Independent reset facts preserve the complete channel."""
        circuit = QuantumCircuit(3)
        circuit.reset(0)
        circuit.reset(1)
        circuit.ccx(0, 1, 2)
        result = PassManager(OptimizeToffoliPairs()).run(circuit)
        self.assertEqual(result.count_ops(), {"reset": 2})
        _assert_reset_equivalent(circuit, result)

    def test_standard_control_restrictions(self):
        """Control restrictions are channel-exact inside a Toffoli-bearing circuit."""
        families = (
            gates.CXGate,
            gates.CYGate,
            gates.CZGate,
            gates.CPhaseGate,
            gates.CU1Gate,
            gates.CCXGate,
            gates.CCZGate,
            gates.CSGate,
            gates.CSdgGate,
            gates.CSwapGate,
        )
        for family in families:
            parameters = (0.37,) if family in (gates.CPhaseGate, gates.CU1Gate) else ()
            controls = family(*parameters).num_ctrl_qubits
            for state in range(1 << controls):
                for known in (0, 1):
                    gate = family(*parameters, ctrl_state=state)
                    circuit = QuantumCircuit(max(3, gate.num_qubits))
                    circuit.ccx(0, 1, 2)
                    circuit.reset(0)
                    if known:
                        circuit.x(0)
                    circuit.append(gate, circuit.qubits[: gate.num_qubits])
                    with self.subTest(family=family.__name__, state=state, known=known):
                        result = PassManager(OptimizeToffoliPairs()).run(circuit)
                        self.assertNotEqual(result, circuit)
                        _assert_reset_equivalent(circuit, result)

    def test_mutable_standard_gate_rejects_changed_base(self):
        """The planner rejects retained standard gates with modified base metadata."""
        gate = CCXGate().to_mutable()
        gate.base_gate = HGate()
        ops = [(Reset(), (0,), ()), (XGate(), (0,), ()), (gate, (0, 1, 2), ())]
        original = list(ops)
        self.assertEqual(pair_module._plan(ops, OptimizeToffoliPairs().cfg), {})
        self.assertEqual(ops, original)


class TestToffoliDefinitionExpansion(QiskitTestCase):
    """Check bounded exact substitution of custom CCX definitions."""

    def test_definition_definition_global_phase(self):
        """Definition substitution preserves both definition and circuit phase."""
        definition = QuantumCircuit(3, name="hidden_ccx")
        definition.global_phase = 0.371
        definition.ccx(0, 1, 2)
        definition.ccx(0, 1, 2)
        circuit = QuantumCircuit(3)
        circuit.global_phase = 0.217
        circuit.append(definition.to_gate(), [0, 1, 2])
        result = PassManager(OptimizeToffoliPairs(basis_gates=["cx", "rz", "sx", "x"])).run(circuit)
        self.assertEqual(result.count_ops(), {})
        self.assertAlmostEqual(result.global_phase, 0.588)
        self.assertEqual(Operator(circuit), Operator(result))

    def test_definition_nested_parameter_definition(self):
        """Nested custom gates expose CCX pairs without losing parameters."""
        angle = Parameter("angle")
        inner = QuantumCircuit(3, name="inner")
        inner.ccx(0, 1, 2)
        inner.p(angle, 2)
        inner.ccx(0, 1, 2)
        outer = QuantumCircuit(3, name="outer")
        outer.append(inner.to_gate(), [0, 1, 2])
        circuit = QuantumCircuit(3)
        circuit.append(outer.to_gate(), [0, 1, 2])
        result = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
        self.assertNotIn("outer", result.count_ops())
        self.assertNotIn("inner", result.count_ops())
        self.assertEqual(result.count_ops().get("rccx"), 2)
        self.assertNotIn("ccx", result.count_ops())
        self.assertEqual(result.parameters, circuit.parameters)
        self.assertEqual(
            Operator(circuit.assign_parameters({angle: 0.39})),
            Operator(result.assign_parameters({angle: 0.39})),
        )

    def test_native_definition_no_op(self):
        """A native custom gate keeps its materialized definition opaque."""
        definition = QuantumCircuit(3, name="hidden_ccx")
        definition.ccx(0, 1, 2)
        definition.ccx(0, 1, 2)
        circuit = QuantumCircuit(3)
        circuit.append(definition.to_gate(), [0, 1, 2])
        self.assertEqual(
            PassManager(OptimizeToffoliPairs(basis_gates=["hidden_ccx"])).run(circuit), circuit
        )

    def test_definition_opaque_no_op(self):
        """Opaque gates cannot be expanded or supply semantic metadata."""
        circuit = QuantumCircuit(3)
        circuit.append(Gate("opaque", 3, []), [0, 1, 2])
        self.assertEqual(
            PassManager(OptimizeToffoliPairs(basis_gates=["cx", "rz", "sx", "x"])).run(circuit),
            circuit,
        )

    def test_definition_bounded_expansion_can_need_second_run(self):
        """Definition expansion stops at its explicit per-run depth limit."""
        definition = QuantumCircuit(3, name="leaf")
        definition.ccx(0, 1, 2)
        definition.ccx(0, 1, 2)
        for index in range(6):
            wrapper = QuantumCircuit(3, name=f"layer_{index}")
            wrapper.append(definition.to_gate(), [0, 1, 2])
            definition = wrapper
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.ccx(0, 1, 2)
        circuit.append(definition.to_gate(), [0, 1, 2])
        first = PassManager(OptimizeToffoliPairs(basis_gates=["cx", "rz", "sx", "x"])).run(circuit)
        second = PassManager(OptimizeToffoliPairs(basis_gates=["cx", "rz", "sx", "x"])).run(first)
        self.assertEqual(first.count_ops(), {"leaf": 1})
        self.assertEqual(second.count_ops(), {})
        self.assertEqual(Operator(circuit), Operator(first))
        self.assertEqual(Operator(first), Operator(second))

    def test_definition_without_rewrite_remains_opaque(self):
        """A hidden single CCX does not trigger committed definition expansion."""
        definition = QuantumCircuit(3, name="single_ccx", global_phase=0.371)
        definition.ccx(0, 1, 2)
        circuit = QuantumCircuit(3, global_phase=0.217)
        circuit.append(definition.to_gate(), range(3))
        for options in ({"basis_gates": ["cx"]}, {"target": _target()}):
            with self.subTest(options=options):
                result = PassManager(OptimizeToffoliPairs(**options)).run(circuit)
                self.assertEqual(result, circuit)
                self.assertEqual(Operator(result), Operator(circuit))

    def test_definition_expansion_with_unrelated_reset_fold(self):
        """An accepted reset fold commits the scratch DAG and its exact expansion."""
        definition = QuantumCircuit(3, name="single_ccx", global_phase=0.371)
        definition.ccx(0, 1, 2)
        circuit = QuantumCircuit(5)
        circuit.append(definition.to_gate(), range(3))
        circuit.reset(3)
        circuit.cx(3, 4)
        expected = QuantumCircuit(5, global_phase=0.371)
        expected.ccx(0, 1, 2)
        expected.reset(3)
        result = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
        self.assertEqual(result, expected)
        _assert_reset_equivalent(circuit, result)


class TestToffoliIntegration(QiskitTestCase):
    """Check measurement boundaries, preset wiring and bounded repeatability."""

    def test_measurement_in_cone_no_op(self):
        """A measurement on an active control blocks pairing across it."""
        circuit = QuantumCircuit(3, 1)
        circuit.ccx(0, 1, 2)
        circuit.measure(0, 0)
        circuit.ccx(0, 1, 2)
        self.assertEqual(
            PassManager(OptimizeToffoliPairs(basis_gates=["cx", "rz", "sx", "x"])).run(circuit),
            circuit,
        )

    def test_measurement_outside_cone(self):
        """A disjoint measurement remains wired while the exact pair is replaced."""
        circuit = QuantumCircuit(4, 1)
        circuit.ccx(0, 1, 2)
        circuit.measure(3, 0)
        circuit.ccx(0, 1, 2)
        result = PassManager(OptimizeToffoliPairs(basis_gates=["cx", "rz", "sx", "x"])).run(circuit)
        expected = QuantumCircuit(4, 1)
        expected.measure(3, 0)
        self.assertEqual(circuit_to_dag(result), circuit_to_dag(expected))

    def test_reset_in_cone_blocks_pair(self):
        """A reset on the unknown target blocks pairing without creating control facts."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.reset(2)
        circuit.ccx(0, 1, 2)
        self.assertEqual(
            PassManager(OptimizeToffoliPairs(basis_gates=["cx", "rz", "sx", "x"])).run(circuit),
            circuit,
        )

    def test_control_flow_in_cone_no_op(self):
        """A conditional operation in the active cone blocks the rewrite."""
        circuit = QuantumCircuit(3, 1)
        circuit.ccx(0, 1, 2)
        with circuit.if_test((circuit.clbits[0], True)):
            circuit.x(0)
        circuit.ccx(0, 1, 2)
        self.assertEqual(
            PassManager(OptimizeToffoliPairs(basis_gates=["cx", "rz", "sx", "x"])).run(circuit),
            circuit,
        )

    def test_control_flow_outside_cone(self):
        """A disjoint control-flow block remains intact after exact pairing."""
        circuit = QuantumCircuit(4, 1)
        circuit.ccx(0, 1, 2)
        with circuit.if_test((circuit.clbits[0], True)):
            circuit.x(3)
        circuit.ccx(0, 1, 2)
        result = PassManager(OptimizeToffoliPairs(basis_gates=["cx", "rz", "sx", "x"])).run(circuit)
        self.assertNotIn("ccx", result.count_ops())
        self.assertEqual(result.count_ops().get("if_else", 0), 1)
        before = next(item for item in circuit.data if item.operation.name == "if_else")
        after = next(item for item in result.data if item.operation.name == "if_else")
        self.assertEqual(after.operation, before.operation)
        self.assertEqual(after.clbits, before.clbits)
        self.assertEqual(after.qubits, before.qubits)

    def test_classical_and_register_metadata(self):
        """In-place DAG rewrites preserve registers and circuit metadata."""
        qr = QuantumRegister(3, "data")
        cr = ClassicalRegister(1, "flag")
        circuit = QuantumCircuit(qr, cr, name="named", metadata={"key": "value"})
        circuit.ccx(0, 1, 2)
        circuit.p(0.3, 2)
        circuit.ccx(0, 1, 2)
        circuit.measure(2, 0)
        result = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
        self.assertEqual(result.qregs, circuit.qregs)
        self.assertEqual(result.count_ops().get("rccx"), 2)
        self.assertEqual(result.cregs, circuit.cregs)
        self.assertEqual(result.metadata, circuit.metadata)
        self.assertEqual(result.name, circuit.name)
        self.assertEqual(
            Operator(circuit.remove_final_measurements(inplace=False)),
            Operator(result.remove_final_measurements(inplace=False)),
        )

    def test_qram_pair_window(self):
        """Two CCX pair windows preserve the circuit operator independently."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.cx(0, 3)
        circuit.ccx(0, 1, 2)
        circuit.h(2)
        circuit.ccx(0, 1, 2)
        circuit.cx(2, 3)
        circuit.x(3)
        circuit.cx(2, 3)
        circuit.ccx(0, 1, 2)
        result = PassManager(OptimizeToffoliPairs(basis_gates=["cx", "rz", "sx", "x"])).run(circuit)
        self.assertNotIn("ccx", result.count_ops())
        self.assertEqual(result.count_ops().get("rccx", 0), 0)
        self.assertEqual(Operator(circuit), Operator(result))

    def test_qram_collective_window(self):
        """A composite basis-state permutation preserves the circuit operator."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.x(0)
        circuit.cx(3, 1)
        circuit.ccx(0, 3, 1)
        circuit.ccx(0, 1, 2)
        result = PassManager(OptimizeToffoliPairs(basis_gates=["cx", "rz", "sx", "x"])).run(circuit)
        self.assertEqual(Operator(circuit), Operator(result))

    def test_deterministic_repeated_runs(self):
        """Independent pass instances give the same circuit for the same input."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.x(0)
        circuit.cx(0, 3)
        circuit.x(0)
        circuit.ccx(1, 0, 2)
        first = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
        second = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
        self.assertEqual(first, second)
        self.assertEqual(Operator(circuit), Operator(first))

    def test_idempotent_pair_replacement(self):
        """A completed RCCX pair replacement is unchanged on a second run."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.p(0.3, 2)
        circuit.ccx(0, 1, 2)
        first = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
        self.assertEqual(first.count_ops().get("rccx"), 2)
        second = PassManager(OptimizeToffoliPairs(target=_target())).run(first)
        self.assertEqual(second, first)

    def test_idempotent_reset_folding(self):
        """A completed known-one control restriction is unchanged on rerun."""
        circuit = QuantumCircuit(3)
        circuit.reset(0)
        circuit.x(0)
        circuit.ccx(0, 1, 2)
        first = PassManager(OptimizeToffoliPairs()).run(circuit)
        second = PassManager(OptimizeToffoliPairs()).run(first)
        self.assertEqual(second, first)

    def test_default_wiring(self):
        """O2/O3 run the pass before synthesis and retain exact unitary action."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.p(0.37, 2)
        circuit.ccx(0, 1, 2)
        for level in (2, 3):
            with self.subTest(level=level):
                observed = []
                manager = generate_preset_pass_manager(
                    level,
                    basis_gates=["cx", "rz", "sx", "x"],
                    seed_transpiler=11,
                )
                result = manager.run(
                    circuit, callback=lambda pass_, **_: observed.append(pass_.name())
                )
                self.assertLess(
                    observed.index("ContainsInstruction"), observed.index("OptimizeToffoliPairs")
                )
                self.assertLess(
                    observed.index("OptimizeToffoliPairs"), observed.index("HighLevelSynthesis")
                )
                self.assertEqual(Operator(circuit), Operator(result))

    def test_bounded_window_can_need_second_run(self):
        """The single bounded sweep does not promise a global fixed point."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        for _ in range(3):
            circuit.id(2)
        circuit.ccx(0, 1, 3)
        circuit.ccx(0, 1, 3)
        for _ in range(3):
            circuit.id(2)
        circuit.ccx(0, 1, 2)
        with patch.dict(pair_module._CONFIG, window=6):
            first = PassManager(OptimizeToffoliPairs(hls_config=HLSConfig())).run(circuit)
            second = PassManager(OptimizeToffoliPairs(hls_config=HLSConfig())).run(first)
        self.assertEqual(first.count_ops(), {"ccx": 2, "id": 6})
        self.assertEqual(second.count_ops(), {"id": 6})
        self.assertEqual(Operator(circuit), Operator(first))
        self.assertEqual(Operator(first), Operator(second))


class TestToffoliInitialZero(QiskitTestCase):
    """Distinguish the initial-state contract from arbitrary-input exactness."""

    @staticmethod
    def _assert_initial_state(before, after):
        """Compare the zero-input output column without global-phase alignment."""
        np.testing.assert_allclose(
            Operator(before).data[:, 0], Operator(after).data[:, 0], atol=1e-12, rtol=0
        )

    def test_single_zero_control_requires_input_contract(self):
        """Initial-zero folding requires explicit state-contract authorization."""
        circuit = QuantumCircuit(3, global_phase=0.37)
        circuit.h(1)
        circuit.ccx(0, 1, 2)
        arbitrary = PassManager(OptimizeToffoliPairs()).run(circuit)
        self.assertEqual(arbitrary, circuit)
        self.assertEqual(Operator(arbitrary), Operator(circuit))
        result = PassManager(
            OptimizeToffoliPairs(initial_zero=True, qubits_initially_zero=True)
        ).run(circuit)
        expected = QuantumCircuit(3, global_phase=circuit.global_phase)
        expected.h(1)
        self.assertEqual(result, expected)
        self._assert_initial_state(circuit, result)
        self.assertFalse(np.allclose(Operator(circuit).data, Operator(result).data))

    def test_satisfied_controls_reduce_to_cx_or_x(self):
        """Known satisfied controls reduce CCX while preserving the zero column."""
        for satisfied in (1, 2):
            circuit = QuantumCircuit(3, global_phase=-0.23)
            circuit.x(0)
            if satisfied == 1:
                circuit.h(1)
            else:
                circuit.x(1)
            circuit.ccx(0, 1, 2)
            expected = circuit.copy()
            expected.data = expected.data[:-1]
            if satisfied == 1:
                expected.cx(1, 2)
            else:
                expected.x(2)
            with self.subTest(satisfied=satisfied):
                result = PassManager(
                    OptimizeToffoliPairs(initial_zero=True, qubits_initially_zero=True)
                ).run(circuit)
                self.assertEqual(result, expected)
                self._assert_initial_state(circuit, result)

    def test_hadamard_pair_exposes_initial_zero(self):
        """Exact Hadamard cancellation can expose an initial known zero."""
        circuit = QuantumCircuit(4, global_phase=0.17)
        circuit.h(0)
        circuit.x(3)
        circuit.h(0)
        circuit.h(1)
        circuit.ccx(0, 1, 2)
        expected = QuantumCircuit(4, global_phase=circuit.global_phase)
        expected.x(3)
        expected.h(1)
        result = PassManager(
            OptimizeToffoliPairs(initial_zero=True, qubits_initially_zero=True)
        ).run(circuit)
        self.assertEqual(result, expected)
        self._assert_initial_state(circuit, result)
        self.assertEqual(PassManager(OptimizeToffoliPairs()).run(circuit), circuit)

    def test_unknown_controls_do_not_fold(self):
        """Unknown controls cannot be simplified from initial-zero facts."""
        for control in (HGate(), _NonstandardX(), _NonstandardH()):
            circuit = QuantumCircuit(3)
            circuit.append(control, [0])
            circuit.h(1)
            circuit.ccx(0, 1, 2)
            with self.subTest(control=type(control).__name__):
                result = PassManager(
                    OptimizeToffoliPairs(initial_zero=True, qubits_initially_zero=True)
                ).run(circuit)
                self.assertEqual(result, circuit)
                self._assert_initial_state(circuit, result)

    def test_custom_hadamard_does_not_cancel_standard_hadamard(self):
        """Custom Hadamard semantics cannot cancel a standard Hadamard."""
        circuit = QuantumCircuit(3)
        circuit.h(0)
        circuit.append(_NonstandardH(), [0])
        circuit.h(1)
        circuit.ccx(0, 1, 2)
        result = PassManager(
            OptimizeToffoliPairs(initial_zero=True, qubits_initially_zero=True)
        ).run(circuit)
        self.assertEqual(result, circuit)
        self._assert_initial_state(circuit, result)

    def test_barrier_invalidates_initial_values(self):
        """A barrier prevents initial-known values from reaching a later gate."""
        circuit = QuantumCircuit(3)
        circuit.barrier()
        circuit.ccx(0, 1, 2)
        self.assertEqual(
            PassManager(OptimizeToffoliPairs(initial_zero=True, qubits_initially_zero=True)).run(
                circuit
            ),
            circuit,
        )

    def test_measurement_does_not_infer_unknown_outcome(self):
        """Measurement preserves knowledge without inventing an unknown outcome."""
        circuit = QuantumCircuit(3, 1)
        circuit.h(0)
        circuit.measure(0, 0)
        circuit.h(1)
        circuit.ccx(0, 1, 2)
        self.assertEqual(
            PassManager(OptimizeToffoliPairs(initial_zero=True, qubits_initially_zero=True)).run(
                circuit
            ),
            circuit,
        )

    def test_known_value_survives_measurement(self):
        """Measuring a known control retains its value without inferring unknown bits."""
        for value in (0, 1):
            circuit = QuantumCircuit(3, 1, global_phase=0.23)
            circuit.h(1)
            if value:
                circuit.x(0)
            circuit.measure(0, 0)
            circuit.ccx(0, 1, 2)
            expected = circuit.copy()
            expected.data = expected.data[:-1]
            if value:
                expected.cx(1, 2)
            with self.subTest(value=value):
                result = PassManager(
                    OptimizeToffoliPairs(initial_zero=True, qubits_initially_zero=True)
                ).run(circuit)
                self.assertEqual(result, expected)
                before = circuit.copy()
                after = result.copy()
                before.data = [item for item in before.data if item.operation.name != "measure"]
                after.data = [item for item in after.data if item.operation.name != "measure"]
                self._assert_initial_state(before, after)

    def test_folded_replacement_respects_synthesis_ownership(self):
        """A state-only fold cannot introduce a synthesis-owned replacement gate."""
        for replacement in ("cx", "x"):
            circuit = QuantumCircuit(3, global_phase=0.11)
            circuit.x(0)
            if replacement == "cx":
                circuit.h(1)
            else:
                circuit.x(1)
            circuit.ccx(0, 1, 2)
            with self.subTest(replacement=replacement):
                result = PassManager(
                    OptimizeToffoliPairs(
                        initial_zero=True,
                        qubits_initially_zero=True,
                        hls_config=HLSConfig(**{replacement: ["default"]}),
                    )
                ).run(circuit)
                self.assertEqual(result, circuit)
                self._assert_initial_state(circuit, result)

    def test_seeded_initial_zero_columns(self):
        """Random small circuits preserve the zero column, including its global phase."""
        rng = np.random.default_rng(7813)
        changed = 0
        for trial in range(48):
            width = int(rng.integers(3, 6))
            circuit = QuantumCircuit(width, global_phase=float(rng.uniform(-np.pi, np.pi)))
            circuit.ccx(*[int(q) for q in rng.choice(width, 3, replace=False)])
            for _ in range(int(rng.integers(8, 25))):
                kind = int(rng.integers(16))
                qubits = [int(q) for q in rng.permutation(width)]
                if kind < 4:
                    circuit.append(CCXGate(ctrl_state=kind), qubits[:3])
                elif kind == 4:
                    circuit.x(qubits[0])
                elif kind == 5:
                    circuit.y(qubits[0])
                elif kind == 6:
                    circuit.h(qubits[0])
                elif kind == 7:
                    circuit.h(qubits[0])
                    circuit.h(qubits[0])
                elif kind == 8:
                    circuit.cx(*qubits[:2])
                elif kind == 9:
                    circuit.cx(*qubits[:2], ctrl_state=0)
                elif kind == 10:
                    circuit.swap(*qubits[:2])
                elif kind == 11:
                    circuit.cz(*qubits[:2])
                elif kind == 12:
                    circuit.cswap(*qubits[:3])
                elif kind == 13:
                    circuit.rz(float(rng.uniform(-np.pi, np.pi)), qubits[0])
                elif kind == 14:
                    circuit.cp(float(rng.uniform(-np.pi, np.pi)), *qubits[:2])
                else:
                    circuit.t(qubits[0])
            for options in ({}, {"target": _target()}):
                with self.subTest(trial=trial, options=options):
                    result = PassManager(
                        OptimizeToffoliPairs(
                            initial_zero=True, qubits_initially_zero=True, **options
                        )
                    ).run(circuit)
                    changed += result != circuit
                    self._assert_initial_state(circuit, result)
        self.assertGreater(changed, 0)

    def test_large_unpaired_circuit_avoids_python_plan(self):
        """One CCX does not trigger a full Python scan beyond the bounded state path."""
        circuit = QuantumCircuit(3)
        circuit.h(range(3))
        for _ in range(4097):
            circuit.rz(0.13, 0)
        circuit.ccx(0, 1, 2)
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                with patch.object(pair_module, "_dag_ops", side_effect=AssertionError):
                    result = PassManager(
                        OptimizeToffoliPairs(initial_zero=enabled, qubits_initially_zero=True)
                    ).run(circuit)
                self.assertEqual(result, circuit)

    def test_control_flow_is_not_traversed(self):
        """Control-flow bodies remain opaque to initial-zero folding."""
        circuit = QuantumCircuit(3, 1)
        with circuit.if_test((circuit.clbits[0], 1)):
            circuit.ccx(0, 1, 2)
        circuit.ccx(0, 1, 2)
        self.assertEqual(
            PassManager(OptimizeToffoliPairs(initial_zero=True, qubits_initially_zero=True)).run(
                circuit
            ),
            circuit,
        )

    def test_reset_folding_remains_available_without_initial_zero(self):
        """Reset-established folds retain their arbitrary-input semantics."""
        circuit = QuantumCircuit(3, global_phase=0.41)
        circuit.reset(0)
        circuit.x(0)
        circuit.ccx(0, 1, 2)
        result = PassManager(OptimizeToffoliPairs(qubits_initially_zero=False)).run(circuit)
        expected = QuantumCircuit(3, global_phase=circuit.global_phase)
        expected.reset(0)
        expected.x(0)
        expected.cx(1, 2)
        self.assertEqual(result, expected)
        _assert_reset_equivalent(circuit, result)

    def test_initial_zero_respects_synthesis_ownership(self):
        """State-only folding retains synthesis-owned CCX operations."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        result = PassManager(
            OptimizeToffoliPairs(
                initial_zero=True, qubits_initially_zero=True, hls_config=HLSConfig(ccx=[])
            )
        ).run(circuit)
        self.assertEqual(result, circuit)

    def test_initial_zero_preserves_configured_hadamards(self):
        """Configured Hadamard endpoints are retained before state folding."""
        circuit = QuantumCircuit(3)
        circuit.h(0)
        circuit.h(0)
        circuit.h(1)
        circuit.ccx(0, 1, 2)
        result = PassManager(
            OptimizeToffoliPairs(
                initial_zero=True,
                qubits_initially_zero=True,
                target=_target(),
                hls_config=HLSConfig(h=[]),
            )
        ).run(circuit)
        self.assertEqual(result, circuit)
        self._assert_initial_state(circuit, result)

    def test_initial_zero_does_not_introduce_unsupported_gate(self):
        """State folding cannot introduce a gate unsupported by the basis."""
        circuit = QuantumCircuit(3)
        circuit.x(0)
        circuit.h(1)
        circuit.ccx(0, 1, 2)
        result = PassManager(
            OptimizeToffoliPairs(
                initial_zero=True, qubits_initially_zero=True, basis_gates=["ccx", "h", "x"]
            )
        ).run(circuit)
        self.assertEqual(result, circuit)

    def test_initial_zero_does_not_construct_runtime_operators(self):
        """Initial-zero folding uses analytic facts without dense operators."""
        circuit = QuantumCircuit(3)
        circuit.h(0)
        circuit.h(0)
        circuit.h(1)
        circuit.ccx(0, 1, 2)
        with (
            patch.object(pair_module, "Operator", side_effect=AssertionError, create=True),
            patch("qiskit.quantum_info.Operator", side_effect=AssertionError),
        ):
            result = OptimizeToffoliPairs(initial_zero=True, qubits_initially_zero=True).run(
                circuit_to_dag(circuit)
            )
        self.assertEqual(result.count_ops(), {"h": 1})

    def test_presets_require_explicit_initial_zero_option(self):
        """The input-state flag alone never enables state-only gate folding."""
        circuit = QuantumCircuit(3, global_phase=0.29)
        circuit.h(1)
        circuit.ccx(0, 1, 2)
        for level in (2, 3):
            for initially_zero in (False, True):
                for enabled in (False, True):
                    observed = []

                    def capture(pass_, dag, **_):
                        if isinstance(pass_, OptimizeToffoliPairs):
                            observed.append(dict(dag.count_ops()))

                    config = PassManagerConfig(
                        basis_gates=["cx", "rz", "sx", "x"],
                        qubits_initially_zero=initially_zero,
                        enable_toffoli_initial_zero=enabled,
                    )
                    manager = DefaultInitPassManager().pass_manager(config, level)
                    result = manager.run(circuit, callback=capture)
                    with self.subTest(level=level, initially_zero=initially_zero, enabled=enabled):
                        folded = initially_zero and enabled
                        self.assertEqual(len(observed), 1)
                        self.assertEqual(observed[0].get("ccx", 0), 0 if folded else 1)
                        self._assert_initial_state(circuit, result)
                        if not folded:
                            np.testing.assert_allclose(
                                Operator(result).data, Operator(circuit).data, atol=1e-12, rtol=0
                            )

    def test_default_presets_preserve_full_unitary(self):
        """Default O2/O3 preserve controlled gates even with a lone unrelated CCX."""
        circuit = QuantumCircuit(5, global_phase=0.19)
        circuit.cx(0, 1)
        circuit.cz(1, 2)
        circuit.h(3)
        circuit.ccx(3, 4, 2)
        lone = QuantumCircuit(3, global_phase=-0.17)
        lone.ccx(0, 1, 2)
        for level in (2, 3):
            for original in (circuit, lone):
                for options in (
                    {},
                    {"qubits_initially_zero": True},
                    {"qubits_initially_zero": False},
                ):
                    with self.subTest(level=level, qubits=original.num_qubits, options=options):
                        result = transpile(
                            original,
                            basis_gates=["cx", "rz", "sx", "x"],
                            optimization_level=level,
                            seed_transpiler=11,
                            **options,
                        )
                        np.testing.assert_allclose(
                            Operator(result).data, Operator(original).data, atol=1e-12, rtol=0
                        )

    def test_initial_state_flag_alone_does_not_enable_folding(self):
        """Standalone input-state knowledge also needs the separate opt-in."""
        circuit = QuantumCircuit(3)
        circuit.h(1)
        circuit.ccx(0, 1, 2)
        for options in ({"qubits_initially_zero": True}, {"initial_zero": True}):
            with self.subTest(options=options):
                self.assertEqual(PassManager(OptimizeToffoliPairs(**options)).run(circuit), circuit)

    def test_lower_levels_do_not_add_pair_pass(self):
        """Levels zero and one do not include the private pair pass."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        for level in (0, 1):
            observed = []
            manager = generate_preset_pass_manager(
                level, basis_gates=["cx", "rz", "sx", "x"], qubits_initially_zero=True
            )
            manager.run(circuit, callback=lambda pass_, **_: observed.append(pass_.name()))
            with self.subTest(level=level):
                self.assertNotIn("OptimizeToffoliPairs", observed)


class TestToffoliReviewBoundaries(QiskitTestCase):
    """Preserve compiler directives, synthesis ownership and target representation."""

    @staticmethod
    def _pair(phase=True):
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        if phase:
            circuit.rz(0.37, 2)
        circuit.ccx(0, 1, 2)
        return circuit

    def test_barrier_pair_boundary(self):
        """A full barrier preserves both CCX gates, including an adjacent pair."""
        for phase in (False, True):
            with self.subTest(phase=phase):
                circuit = QuantumCircuit(4)
                circuit.ccx(0, 1, 2)
                circuit.barrier()
                if phase:
                    circuit.rz(0.37, 2)
                circuit.ccx(0, 1, 2)
                self.assertEqual(
                    PassManager(OptimizeToffoliPairs(basis_gates=["cx"])).run(circuit), circuit
                )

    def test_partial_barrier_boundary(self):
        """A barrier on any pair wire blocks optimization across that directive."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.barrier(0)
        circuit.ccx(0, 1, 2)
        self.assertEqual(
            PassManager(OptimizeToffoliPairs(basis_gates=["cx"])).run(circuit), circuit
        )

    def test_disjoint_barrier_boundary(self):
        """A disjoint barrier also delimits the topological optimization region."""
        # Explicit insertion fixes its position in the pass's chosen linearization.
        circuit = self._pair(False)
        dag = circuit_to_dag(circuit)
        ops = pair_module._dag_ops(dag)[1]
        from qiskit.circuit import Barrier

        ops.insert(1, (Barrier(1), (3,), ()))
        optimizer = OptimizeToffoliPairs(basis_gates=["cx"])
        self.assertEqual(pair_module._plan(ops, optimizer.cfg), {})

    def test_reset_facts_stop_at_barrier(self):
        """Known basis states established before a barrier do not fold later gates."""
        for wires in ((0,), (0, 1)):
            with self.subTest(wires=wires):
                circuit = QuantumCircuit(2)
                circuit.reset(0)
                circuit.barrier(*wires)
                circuit.cx(0, 1)
                self.assertEqual(PassManager(OptimizeToffoliPairs()).run(circuit), circuit)

    def test_disjoint_barrier_clears_reset_facts(self):
        """Reset-state propagation obeys even a disjoint linearized directive."""
        from qiskit.circuit import Barrier

        ops = [(Reset(), (0,), ()), (Barrier(1), (2,), ()), (CXGate(), (0, 1), ())]
        self.assertEqual(pair_module._plan(ops, OptimizeToffoliPairs().cfg), {})

    def test_barrier_preset_levels(self):
        """The init stage at levels 2 and 3 retains CCX pairs across barriers."""
        for level in (2, 3):
            circuit = QuantumCircuit(3)
            circuit.ccx(0, 1, 2)
            circuit.barrier()
            circuit.ccx(0, 1, 2)
            manager = generate_preset_pass_manager(
                level, basis_gates=["ccx", "cx", "rz", "sx", "x"]
            )
            result = manager.run(circuit)
            with self.subTest(level=level):
                self.assertEqual(result.count_ops().get("ccx"), 2)
                self.assertEqual(Operator(result), Operator(circuit))

    def test_explicit_target_enables_relative_pair(self):
        """An explicit target without native CCX permits relative-phase replacement."""
        circuit = self._pair()
        result = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
        self.assertEqual(result.count_ops().get("rccx"), 2)
        self.assertNotIn("ccx", result.count_ops())
        self.assertEqual(Operator(result), Operator(circuit))

    def test_unconstrained_and_nonuniversal_basis_skip_relative_search(self):
        """Missing translation support retains the original CCX representation."""
        circuit = self._pair()
        for basis in (None, [], ["cx"]):
            with self.subTest(basis=basis):
                result = PassManager(OptimizeToffoliPairs(basis_gates=basis)).run(circuit)
                self.assertEqual(result, circuit)
                self.assertEqual(Operator(result), Operator(circuit))

    def test_equivalent_basis_and_target_outputs(self):
        """Equivalent constraints give the same raw output and global phase."""
        for basis in (
            ["cx", "rz", "sx", "x"],
            ["cx", "u"],
            ["h", "t", "tdg", "cx"],
            ["ccx", "rz"],
            ["cx"],
        ):
            circuit = QuantumCircuit(3, global_phase=0.371)
            circuit.ccx(0, 1, 2)
            circuit.t(2)
            circuit.ccx(1, 0, 2)
            by_basis = PassManager(OptimizeToffoliPairs(basis_gates=basis)).run(circuit)
            by_target = PassManager(OptimizeToffoliPairs(target=_target(basis))).run(circuit)
            with self.subTest(basis=basis):
                self.assertEqual(by_basis, by_target)
                np.testing.assert_allclose(
                    Operator(by_basis).data, Operator(circuit).data, atol=1e-12, rtol=0
                )

    def test_equivalent_basis_and_target_presets(self):
        """Preset translation uses the same constraints regardless of their spelling."""
        for basis in (["cx", "rz", "sx", "x"], ["cx", "u"], ["h", "t", "tdg", "cx"]):
            circuit = QuantumCircuit(3, global_phase=-0.217)
            circuit.ccx(0, 1, 2)
            circuit.t(2)
            circuit.ccx(0, 1, 2)
            for level in (2, 3):
                common = {"seed_transpiler": 11, "init_method": "default"}
                by_basis = generate_preset_pass_manager(level, basis_gates=basis, **common).run(
                    circuit
                )
                by_target = generate_preset_pass_manager(
                    level, target=_target(basis), **common
                ).run(circuit)
                with self.subTest(basis=basis, level=level):
                    self.assertEqual(by_basis, by_target)
                    np.testing.assert_allclose(
                        Operator(by_basis).data, Operator(circuit).data, atol=1e-12, rtol=0
                    )

    def test_exact_cancellation_in_all_configurations(self):
        """Exact cancellation stays enabled with a target, a basis, or neither."""
        circuit = self._pair(False)
        for options in (
            {},
            {"basis_gates": ["cx", "rz", "sx", "x"]},
            {"basis_gates": ["ccx", "rccx", "cx"]},
            {"target": _target()},
        ):
            with self.subTest(options=options):
                result = PassManager(OptimizeToffoliPairs(**options)).run(circuit)
                self.assertEqual(result.count_ops(), {})
                self.assertEqual(Operator(result), Operator(circuit))

    def test_reset_folding_in_all_configurations(self):
        """A reset-established control still folds with each target configuration."""
        circuit = QuantumCircuit(3)
        circuit.reset(0)
        circuit.x(0)
        circuit.ccx(0, 1, 2)
        expected = QuantumCircuit(3)
        expected.reset(0)
        expected.x(0)
        expected.cx(1, 2)
        for options in ({}, {"basis_gates": ["cx", "rz", "sx", "x"]}, {"target": _target()}):
            with self.subTest(options=options):
                result = PassManager(OptimizeToffoliPairs(**options)).run(circuit)
                self.assertEqual(result, expected)
                _assert_reset_equivalent(circuit, result)

    def test_empty_target_retains_pair(self):
        """An empty target cannot translate RCCX and takes precedence over the basis."""
        circuit = self._pair()
        result = PassManager(OptimizeToffoliPairs(target=Target(), basis_gates=["cx"])).run(circuit)
        self.assertEqual(result, circuit)

    def test_preset_relative_search_uses_available_basis(self):
        """Equivalent explicit and internally constructed targets enable relative search."""
        circuit = self._pair()
        for level in (2, 3):
            for options in ({}, {"basis_gates": ["cx", "rz", "sx", "x"]}, {"target": _target()}):
                with self.subTest(level=level, options=options):
                    observed = []

                    def capture(pass_, dag, **_):
                        if isinstance(pass_, OptimizeToffoliPairs):
                            observed.append((pass_.cfg["relative_phase"], dict(dag.count_ops())))

                    result = generate_preset_pass_manager(level, seed_transpiler=11, **options).run(
                        circuit, callback=capture
                    )
                    self.assertEqual(len(observed), 1)
                    relative, counts = observed[0]
                    self.assertEqual(relative, bool(options))
                    self.assertEqual(counts.get("rccx", 0), 2 if relative else 0)
                    self.assertEqual(counts.get("ccx", 0), 0 if relative else 2)
                    self.assertEqual(Operator(result), Operator(circuit))

    def test_backend_relative_pairs(self):
        """Backend targets enable relative pairs, including loose basis overrides."""
        basis = ["cx", "rz", "sx", "x"]
        backend = GenericBackendV2(4, basis_gates=basis, seed=42)
        circuit = self._pair()
        for level in (2, 3):
            for override in (False, True):
                with self.subTest(level=level, override=override):
                    options = {
                        "backend": backend,
                        "seed_transpiler": 11,
                    }
                    if override:
                        options["basis_gates"] = basis
                        with self.assertWarns(UserWarning):
                            manager = generate_preset_pass_manager(level, **options)
                    else:
                        manager = generate_preset_pass_manager(level, **options)
                    counts = []

                    def capture(pass_, dag, **_):
                        if isinstance(pass_, OptimizeToffoliPairs):
                            counts.append(dict(dag.count_ops()))

                    result = manager.init.run(circuit, callback=capture)
                    self.assertEqual(len(counts), 1)
                    self.assertEqual(counts[0].get("rccx"), 2)
                    self.assertNotIn("ccx", counts[0])
                    self.assertEqual(Operator(result), Operator(circuit))

    def test_relative_pair_option(self):
        """Explicit disabling retains CCX pairs without disabling exact cancellation."""
        for level in (2, 3):
            target = _target()
            config = PassManagerConfig(
                target=target,
                basis_gates=list(target.operation_names),
                enable_toffoli_phase_pairs=False,
            )
            manager = DefaultInitPassManager().pass_manager(config, level)
            for phase in (False, True):
                circuit = self._pair(phase)
                counts = []

                def capture(pass_, dag, **_):
                    if isinstance(pass_, OptimizeToffoliPairs):
                        counts.append(dict(dag.count_ops()))

                result = manager.run(circuit, callback=capture)
                with self.subTest(level=level, phase=phase):
                    self.assertEqual(counts[0].get("ccx", 0), 2 if phase else 0)
                    self.assertNotIn("rccx", counts[0])
                    self.assertEqual(Operator(result), Operator(circuit))
        circuit = self._pair()
        self.assertEqual(
            PassManager(OptimizeToffoliPairs(target=_target(), relative_phase=False)).run(circuit),
            circuit,
        )
        definition = QuantumCircuit(3, name="native_disabled")
        definition.ccx(0, 1, 2)
        definition.ccx(0, 1, 2)
        definition.x(0)
        gate = definition.to_gate()
        target = Target(num_qubits=3)
        target.add_instruction(gate)
        circuit = QuantumCircuit(3)
        circuit.append(gate, range(3))
        config = PassManagerConfig(
            target=target,
            basis_gates=["cx", "rz", "sx", "x"],
            enable_toffoli_phase_pairs=False,
        )
        for level in (2, 3):
            with self.subTest(level=level, native_gate=gate.name):
                manager = DefaultInitPassManager().pass_manager(config, level)
                optimizer = manager.to_flow_controller().tasks[0]
                result = PassManager(optimizer).run(circuit)
                self.assertEqual(result, circuit)
                self.assertEqual(Operator(result), Operator(circuit))

    def test_clifford_t_default_init_uses_available_basis(self):
        """Selecting default init with a Clifford+T basis enables equivalent pairing."""
        basis = ["h", "t", "tdg", "cx"]
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.t(2)
        circuit.ccx(0, 1, 2)
        for level in (2, 3):
            for options in ({"basis_gates": basis}, {"target": _target(basis)}):
                with self.subTest(level=level, options=options):
                    observed = []

                    def capture(pass_, dag, **_):
                        if isinstance(pass_, OptimizeToffoliPairs):
                            observed.append((pass_.cfg["relative_phase"], dict(dag.count_ops())))

                    manager = generate_preset_pass_manager(level, init_method="default", **options)
                    result = manager.init.run(circuit, callback=capture)
                    self.assertEqual(len(observed), 1)
                    relative, counts = observed[0]
                    self.assertTrue(relative)
                    self.assertEqual(counts.get("rccx", 0), 2 if relative else 0)
                    self.assertEqual(counts.get("ccx", 0), 0 if relative else 2)
                    self.assertEqual(Operator(result), Operator(circuit))

    def test_native_ccx_keeps_relative_pair(self):
        """Native CCX targets retain the pair and override conflicting basis names."""
        target = Target(num_qubits=4)
        target.add_instruction(CCXGate(), {(0, 1, 2): None})
        target.add_instruction(RZGate(0), {(i,): None for i in range(4)})
        circuit = self._pair()
        for basis in (None, ["cx"]):
            with self.subTest(basis=basis):
                result = PassManager(OptimizeToffoliPairs(target=target, basis_gates=basis)).run(
                    circuit
                )
                self.assertEqual(result, circuit)

    def test_relative_target_precedence(self):
        """A non-CCX target enables replacement despite a conflicting native CCX basis."""
        circuit = self._pair()
        result = PassManager(OptimizeToffoliPairs(target=_target(), basis_gates=["ccx"])).run(
            circuit
        )
        self.assertEqual(result.count_ops().get("rccx"), 2)
        self.assertNotIn("ccx", result.count_ops())
        self.assertEqual(Operator(result), Operator(circuit))

    def test_native_ccx_presets(self):
        """A native CCX basis preserves the pair without introducing CX gates."""
        circuit = self._pair()
        for level in (2, 3):
            result = generate_preset_pass_manager(
                level, basis_gates=["ccx", "cx", "rz", "sx", "x"]
            ).run(circuit)
            with self.subTest(level=level):
                self.assertEqual(result.count_ops().get("ccx"), 2)
                self.assertNotIn("rccx", result.count_ops())
                self.assertEqual(Operator(result), Operator(circuit))

    @staticmethod
    def _hidden(name="native_hidden"):
        definition = QuantumCircuit(3, name=name)
        definition.ccx(0, 1, 2)
        definition.rz(0.37, 2)
        definition.ccx(0, 1, 2)
        return definition.to_gate()

    def test_target_native_custom_gate(self):
        """Native custom definitions remain opaque before physical layout."""
        gate = self._hidden()
        target = Target(num_qubits=3)
        target.add_instruction(gate, {(0, 1, 2): None})
        circuit = QuantumCircuit(3)
        circuit.append(gate, range(3))
        self.assertEqual(PassManager(OptimizeToffoliPairs(target=target)).run(circuit), circuit)
        for level in (2, 3):
            with self.subTest(level=level):
                result = generate_preset_pass_manager(
                    level,
                    target=target,
                    layout_method="trivial",
                    routing_method="none",
                    initial_layout=[0, 1, 2],
                ).run(circuit)
                self.assertEqual(result.count_ops(), {gate.name: 1})

    def test_sparse_no_work_filter(self):
        """Unrelated pairs and dead reset facts leave circuits unchanged."""
        unrelated = QuantumCircuit(6)
        unrelated.ccx(0, 1, 2)
        unrelated.ccx(3, 4, 5)
        terminal = unrelated.copy()
        terminal.reset(0)
        target = QuantumCircuit(6)
        target.reset(0)
        target.rz(0.2, 0)
        target.x(0)
        target.cx(3, 0)
        target.ccx(0, 1, 2)
        target.ccx(3, 4, 5)
        barrier = QuantumCircuit(3)
        barrier.reset(0)
        barrier.barrier()
        barrier.cx(0, 1)
        measured = QuantumCircuit(3, 1)
        measured.reset(0)
        measured.measure(0, 0)
        measured.cx(1, 0)
        for circuit in (unrelated, terminal, target, barrier, measured):
            with self.subTest(circuit=circuit):
                self.assertEqual(
                    PassManager(OptimizeToffoliPairs(basis_gates=["cx"])).run(circuit), circuit
                )

    def test_sparse_filter_preserves_fold_opportunities(self):
        """A live reset in a Toffoli-bearing circuit reaches the full planner."""
        for prefix in ("plain", "x", "diagonal", "measure"):
            circuit = QuantumCircuit(3, 1)
            circuit.ccx(0, 1, 2)
            circuit.reset(0)
            if prefix == "x":
                circuit.x(0)
            elif prefix == "diagonal":
                circuit.rz(0.2, 0)
            elif prefix == "measure":
                circuit.measure(0, 0)
            circuit.cx(0, 1)
            with self.subTest(prefix=prefix):
                result = PassManager(OptimizeToffoliPairs(basis_gates=["cx", "rz", "sx", "x"])).run(
                    circuit
                )
                self.assertNotIn("cx", result.count_ops())

    def test_sparse_filter_follows_reset_wire(self):
        """A diagonal's other wire cannot hide the next fold on the reset wire."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.reset(0)
        circuit.rzz(0.3, 0, 1)
        circuit.cx(0, 2)
        circuit.cx(1, 0)
        result = PassManager(OptimizeToffoliPairs(basis_gates=["cx"])).run(circuit)
        self.assertEqual(result.count_ops().get("cx", 0), 1)

    def test_sparse_filter_preserves_swapped_controls(self):
        """The CCX signature treats swapped controls as the same pair."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.ccx(1, 0, 2)
        self.assertEqual(PassManager(OptimizeToffoliPairs()).run(circuit).size(), 0)

    def test_sparse_filter_uses_types_for_renamed_gates(self):
        """Mutable CCX/reset names cannot hide partners or interacting facts."""
        renamed = CCXGate().to_mutable()
        renamed.name = "cx"
        renamed.base_gate = XGate(label="base_label")
        for partner in (CCXGate(), renamed):
            circuit = QuantumCircuit(3)
            circuit.append(renamed, [0, 1, 2])
            circuit.append(partner, [0, 1, 2])
            with self.subTest(partner=partner.name):
                result = PassManager(OptimizeToffoliPairs()).run(circuit)
                self.assertEqual(result.size(), 0)
        second = Reset().to_mutable()
        second.name = "x"
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.reset(0)
        circuit.append(second, [1])
        circuit.swap(0, 1)
        circuit.cx(1, 2)
        result = PassManager(OptimizeToffoliPairs()).run(circuit)
        self.assertNotIn("cx", result.count_ops())

    def test_session_equivalence_definition_is_opaque(self):
        """Registered custom gates retain their synthesis rule despite cached CCX."""
        gate = self._hidden("toffoli_pair_session_owned")
        rule = gate.definition.decompose(reps=4)
        state = sel.__getstate__()
        self.addCleanup(sel.__setstate__, state)
        sel.add_equivalence(gate, rule)
        circuit = QuantumCircuit(3)
        circuit.append(gate, range(3))
        self.assertEqual(
            PassManager(OptimizeToffoliPairs(basis_gates=["cx"])).run(circuit), circuit
        )
        for level in (2, 3):
            manager = generate_preset_pass_manager(level, basis_gates=["cx", "rz", "sx", "x"])
            with self.subTest(level=level):
                result = manager.run(circuit)
                with patch.object(OptimizeToffoliPairs, "run", side_effect=lambda dag: dag):
                    baseline = manager.run(circuit)
                self.assertEqual(result, baseline)
                self.assertEqual(Operator(result), Operator(circuit))

    def test_nested_session_equivalence_is_opaque(self):
        """A wrapper does not expose CCX through a registered nested gate."""
        gate = self._hidden("toffoli_pair_nested_session_owned")
        state = sel.__getstate__()
        self.addCleanup(sel.__setstate__, state)
        sel.add_equivalence(gate, gate.definition.decompose(reps=4))
        wrapper = QuantumCircuit(3, name="unregistered_session_wrapper")
        wrapper.append(gate, range(3))
        circuit = QuantumCircuit(3)
        circuit.append(wrapper.to_gate(), range(3))
        self.assertEqual(
            PassManager(OptimizeToffoliPairs(basis_gates=["cx"])).run(circuit), circuit
        )

    def test_hls_library_gates_are_opaque(self):
        """Arithmetic and generic controlled gates stay owned by HLS, even eager."""
        for gate in (HalfAdderGate(2), FullAdderGate(2), HGate().control(2, annotated=False)):
            _ = gate.definition
            circuit = QuantumCircuit(gate.num_qubits)
            circuit.append(gate, range(gate.num_qubits))
            with self.subTest(gate=gate.name):
                self.assertEqual(
                    PassManager(OptimizeToffoliPairs(basis_gates=["cx"])).run(circuit), circuit
                )

    def test_hls_config_protects_custom_definition(self):
        """An explicit HLS entry retains ownership over a materialized custom gate."""
        gate = self._hidden("configured")
        circuit = QuantumCircuit(3)
        circuit.append(gate, range(3))
        optimizer = OptimizeToffoliPairs(basis_gates=["cx"], hls_config=HLSConfig(configured=[]))
        self.assertEqual(PassManager(optimizer).run(circuit), circuit)

    def test_installed_plugin_protects_custom_definition(self):
        """Installed plugin ownership is honored without a user HLS config."""
        gate = self._hidden("plugin_owned")
        circuit = QuantumCircuit(3)
        circuit.append(gate, range(3))
        with patch.object(
            pair_module.HighLevelSynthesisPluginManager, "op_names", return_value=["plugin_owned"]
        ):
            self.assertEqual(
                PassManager(OptimizeToffoliPairs(basis_gates=["cx"])).run(circuit), circuit
            )

    def test_nested_native_hls_guards(self):
        """Recursive search does not expose protected definitions through a wrapper."""
        for guard in ("native", "configured", "plugin"):
            gate = self._hidden("protected")
            wrapper = QuantumCircuit(3, name="wrapper")
            wrapper.append(gate, range(3))
            circuit = QuantumCircuit(3)
            circuit.append(wrapper.to_gate(), range(3))
            options = {"basis_gates": ["cx", "protected"] if guard == "native" else ["cx"]}
            if guard == "configured":
                options["hls_config"] = HLSConfig(protected=[])
            with (
                self.subTest(guard=guard),
                patch.object(
                    pair_module.HighLevelSynthesisPluginManager,
                    "op_names",
                    return_value=["protected"] if guard == "plugin" else [],
                ),
            ):
                self.assertEqual(PassManager(OptimizeToffoliPairs(**options)).run(circuit), circuit)

    def test_hls_config_presets(self):
        """Presets at levels 2 and 3 use the configured arithmetic synthesis method."""
        calls = []

        class Recorder(HighLevelSynthesisPlugin):
            def run(self, high_level_object, **kwargs):
                calls.append(high_level_object.name)
                return high_level_object.definition

        for level in (2, 3):
            calls.clear()
            gate = HalfAdderGate(2)
            circuit = QuantumCircuit(gate.num_qubits)
            circuit.append(gate, range(gate.num_qubits))
            config = HLSConfig(**{gate.name: [Recorder()]})
            result = generate_preset_pass_manager(
                level, basis_gates=["cx", "rz", "sx", "x"], hls_config=config
            ).run(circuit)
            with self.subTest(level=level):
                self.assertEqual(calls, [gate.name])
                self.assertEqual(Operator(result), Operator(circuit))

    def test_unitary_definition_is_never_synthesized(self):
        """An eight-qubit unitary gate retains its lazy definition."""
        gate = UnitaryGate(np.eye(256))
        circuit = QuantumCircuit(8)
        circuit.append(gate, range(8))
        dag = circuit_to_dag(circuit)
        with patch.object(UnitaryGate, "_define", side_effect=AssertionError("lazy synthesis")):
            result = OptimizeToffoliPairs(basis_gates=["cx"]).run(dag)
        self.assertIs(result, dag)
        self.assertIsNone(result.op_nodes()[0].op._definition)

    def test_annotated_gate_stays_owned_by_hls(self):
        """Annotated controls are opaque without synthesizing their base definition."""
        circuit = QuantumCircuit(3)
        circuit.append(HGate().control(2, annotated=True), range(3))
        self.assertEqual(
            PassManager(OptimizeToffoliPairs(basis_gates=["cx"])).run(circuit), circuit
        )

    def test_isometry_definition_is_never_synthesized(self):
        """Isometry also stays lazy during a Toffoli-only optimization."""
        gate = Isometry(np.eye(8), 0, 0)
        circuit = QuantumCircuit(3)
        circuit.append(gate, range(3))
        with patch.object(Isometry, "_define", side_effect=AssertionError("lazy synthesis")):
            result = PassManager(OptimizeToffoliPairs(basis_gates=["cx"])).run(circuit)
        self.assertEqual(result, circuit)

    def test_control_flow_body_is_opaque(self):
        """Nested Toffoli pairs stay in their untouched control-flow body."""
        circuit = QuantumCircuit(3, 1)
        with circuit.if_test((circuit.clbits[0], 1)):
            circuit.ccx(0, 1, 2)
            circuit.ccx(0, 1, 2)
        self.assertEqual(
            PassManager(OptimizeToffoliPairs(basis_gates=["cx"])).run(circuit), circuit
        )

    def test_custom_init_bypasses_optimizer(self):
        """Selecting a custom init plugin bypasses the default logical optimizer."""
        from qiskit.transpiler.preset_passmanagers.plugin import PassManagerStagePluginManager

        original = PassManagerStagePluginManager.get_passmanager_stage

        def get_stage(manager, stage, plugin_name, config, optimization_level=None):
            if stage == "init" and plugin_name == "custom_init":
                return PassManager()
            return original(manager, stage, plugin_name, config, optimization_level)

        for level in (2, 3):
            with patch.object(PassManagerStagePluginManager, "get_passmanager_stage", get_stage):
                manager = generate_preset_pass_manager(
                    level, basis_gates=["ccx", "rz"], init_method="custom_init"
                )
            observed = []
            manager.run(self._pair(), callback=lambda pass_, **_: observed.append(pass_.name()))
            with self.subTest(level=level):
                self.assertNotIn("OptimizeToffoliPairs", observed)

    def test_passmanager_config_forwarding(self):
        """Default init forwards target, basis and HLS ownership configuration."""
        gate = self._hidden()
        target = Target(num_qubits=3)
        target.add_instruction(gate, {(0, 1, 2): None})
        config = PassManagerConfig(
            target=target, basis_gates=["cx"], hls_config=HLSConfig(native_hidden=[])
        )
        manager = DefaultInitPassManager().pass_manager(config, 2)
        optimizer = manager.to_flow_controller().tasks[0]
        self.assertEqual(optimizer._native, {"native_hidden"})
        self.assertIs(optimizer._hls_config, config.hls_config)


class TestToffoliDefinitionAndTargetRegressions(QiskitTestCase):
    """Keep custom semantics, synthesis choices and bounded definition search."""

    def test_shared_and_deep_definitions_remain_opaque(self):
        """Shared non-Toffoli definitions and overly deep pairs retain their boundaries."""
        for depth, hidden_pair in ((2, False), (7, True)):
            definition = QuantumCircuit(3, name="shared_leaf")
            if hidden_pair:
                definition.ccx(0, 1, 2)
                definition.ccx(0, 1, 2)
            definition.x(0)
            gate = definition.to_gate()
            for index in range(depth):
                definition = QuantumCircuit(3, name=f"shared_layer_{index}")
                definition.append(gate, range(3), copy=False)
                definition.append(gate, range(3), copy=False)
                gate = definition.to_gate()
            circuit = QuantumCircuit(3)
            circuit.ccx(0, 1, 2)
            circuit.ccx(0, 1, 2)
            circuit.append(gate, range(3), copy=False)
            circuit.append(gate, range(3), copy=False)
            expected = QuantumCircuit(3)
            expected.append(gate, range(3), copy=False)
            expected.append(gate, range(3), copy=False)
            with self.subTest(depth=depth, hidden_pair=hidden_pair):
                result = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
                self.assertEqual(result, expected)
                self.assertEqual(Operator(result), Operator(circuit))

    def test_overridden_definition_is_opaque(self):
        """A public definition can transform its private cached template."""

        class Wrapped(Gate):
            def __init__(self):
                super().__init__("wrapped_template", 3, [])
                self._definition = QuantumCircuit(3)
                self._definition.ccx(0, 1, 2)
                self._definition.ccx(0, 1, 2)

            @property
            def definition(self):
                result = self._definition.copy()
                result.x(0)
                return result

            @definition.setter
            def definition(self, value):
                self._definition = value

        circuit = QuantumCircuit(3)
        circuit.append(Wrapped(), range(3))
        self.assertEqual(
            PassManager(OptimizeToffoliPairs(basis_gates=["cx", "rz", "sx", "x"])).run(circuit),
            circuit,
        )
        for level in (2, 3):
            result = generate_preset_pass_manager(level, basis_gates=["cx", "rz", "sx", "x"]).run(
                circuit
            )
            with self.subTest(level=level):
                np.testing.assert_allclose(
                    Operator(result).data, Operator(circuit).data, atol=1e-12, rtol=0
                )

    def test_no_target_preserves_custom_definition(self):
        """The empty preset target leaves custom gates in their original form."""
        for count in (1, 2):
            definition = QuantumCircuit(3, name="no_target_custom")
            for _ in range(count):
                definition.ccx(0, 1, 2)
            circuit = QuantumCircuit(3)
            circuit.append(definition.to_gate(), range(3))
            for level in (2, 3):
                with self.subTest(count=count, level=level):
                    self.assertEqual(generate_preset_pass_manager(level).run(circuit), circuit)

    def test_unused_definition_clbits_stay_with_synthesis(self):
        """HLS can handle unused clbits that cannot be mapped by DAG substitution."""
        gate = Gate("unused_definition_clbits", 3, [])
        gate.definition = QuantumCircuit(3, 1)
        gate.definition.ccx(0, 1, 2)
        circuit = QuantumCircuit(3)
        circuit.append(gate, range(3))
        self.assertEqual(
            PassManager(OptimizeToffoliPairs(basis_gates=["cx"])).run(circuit), circuit
        )
        for level in (2, 3):
            result = generate_preset_pass_manager(level, basis_gates=["cx", "rz", "sx", "x"]).run(
                circuit
            )
            with self.subTest(level=level):
                np.testing.assert_allclose(
                    Operator(result).data, Operator(circuit).data, atol=1e-12, rtol=0
                )

    def test_fold_preserves_nonuniversal_native_basis(self):
        """A known-one CCX control must not introduce an untranslatable CX."""
        circuit = QuantumCircuit(3)
        circuit.reset(0)
        circuit.x(0)
        circuit.ccx(0, 1, 2)
        target = Target(num_qubits=3)
        for gate in (CCXGate(), XGate(), RZGate(Parameter("theta")), Reset()):
            target.add_instruction(gate)
        for options in ({"basis_gates": ["ccx", "x", "rz", "reset"]}, {"target": target}):
            for level in (2, 3):
                with self.subTest(options=options, level=level):
                    self.assertEqual(
                        generate_preset_pass_manager(level, **options).run(circuit),
                        circuit,
                    )

    def test_fold_respects_session_translation(self):
        """A custom CCX rule can support a basis that cannot synthesize CX."""
        gate = CCXGate()
        state = sel.__getstate__()
        self.addCleanup(sel.__setstate__, state)
        rule = QuantumCircuit(3)
        rule.h(2)
        rule.ccz(0, 1, 2)
        rule.h(2)
        sel.add_equivalence(gate, rule)
        circuit = QuantumCircuit(3)
        circuit.reset(0)
        circuit.x(0)
        circuit.ccx(0, 1, 2)
        for level in (2, 3):
            manager = generate_preset_pass_manager(
                level,
                basis_gates=["ccz", "h", "x", "reset"],
            )
            result = manager.run(circuit)
            with patch.object(OptimizeToffoliPairs, "run", side_effect=lambda dag: dag):
                baseline = manager.run(circuit)
            with self.subTest(level=level):
                self.assertEqual(result, baseline)

    def test_configured_ccx_synthesis_is_preserved(self):
        """A noncancellable pair still reaches the user's chosen CCX method."""
        calls = []

        class Recorder(HighLevelSynthesisPlugin):
            def run(self, high_level_object, **kwargs):
                calls.append(high_level_object.name)
                return high_level_object.definition

        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.p(0.3, 2)
        circuit.ccx(0, 1, 2)
        for level in (2, 3):
            calls.clear()
            manager = generate_preset_pass_manager(
                level, basis_gates=["cx", "rz", "sx", "x"], hls_config=HLSConfig(ccx=[Recorder()])
            )
            result = manager.run(circuit)
            with self.subTest(level=level):
                self.assertEqual(calls, ["ccx", "ccx"])
                np.testing.assert_allclose(
                    Operator(result).data, Operator(circuit).data, atol=1e-12, rtol=0
                )

    def test_native_renamed_ccx_representation_is_preserved(self):
        """A target-native alias must retain its native relative-phase pair."""
        gate = CCXGate().to_mutable()
        gate.name = "native_ccx_alias"
        gate.base_gate = XGate(label="labeled_base")
        target = Target(num_qubits=3)
        target.add_instruction(gate)
        circuit = QuantumCircuit(3)
        circuit.append(gate, range(3))
        circuit.p(0.3, 2)
        circuit.append(gate, range(3))
        self.assertEqual(PassManager(OptimizeToffoliPairs(target=target)).run(circuit), circuit)

    def test_disjoint_barrier_uses_dag_order(self):
        """A disjoint barrier's source position does not order the pair's wires."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.barrier(3)
        circuit.ccx(0, 1, 2)
        dag = circuit_to_dag(circuit)
        self.assertEqual(
            [node.op.name for node in dag.topological_op_nodes()], ["ccx", "ccx", "barrier"]
        )
        result = PassManager(OptimizeToffoliPairs()).run(circuit)
        self.assertEqual(result.count_ops(), {"barrier": 1})
        np.testing.assert_allclose(
            Operator(result).data, Operator(circuit).data, atol=1e-12, rtol=0
        )


class TestToffoliAnalyticActions(QiskitTestCase):
    """Validate analytic actions against independent standard-gate matrices."""

    def test_standard_actions_match_operators(self):
        """Numeric phases, open controls and renamed gates retain exact actions."""
        fixed = (
            gates.IGate,
            gates.XGate,
            gates.YGate,
            gates.ZGate,
            gates.SGate,
            gates.SdgGate,
            gates.TGate,
            gates.TdgGate,
            gates.CXGate,
            gates.CYGate,
            gates.CZGate,
            gates.CCXGate,
            gates.CCZGate,
            gates.CSGate,
            gates.CSdgGate,
            gates.SwapGate,
            gates.CSwapGate,
            gates.RCCXGate,
        )
        parameterized = (
            gates.PhaseGate,
            gates.U1Gate,
            gates.RZGate,
            gates.CPhaseGate,
            gates.CU1Gate,
            gates.RZZGate,
        )
        operations = [family() for family in fixed]
        operations.extend(
            family(angle)
            for family in parameterized
            for angle in (0, np.pi, 0.37, -2 * np.pi, 2 * np.pi)
        )
        operations.extend(
            gate.base_class(*gate.params, ctrl_state=state)
            for gate in tuple(operations)
            if isinstance(gate, ControlledGate)
            for state in range((1 << gate.num_ctrl_qubits) - 1)
        )
        renamed = CCXGate().to_mutable()
        renamed.name = "renamed_ccx"
        operations.append(renamed)
        cache = {}
        for gate in operations:
            with self.subTest(gate=gate.name, parameters=gate.params):
                action = pair_module._action(gate, cache=cache)
                self.assertIsNotNone(action)
                permutation, phases, diagonal = action
                matrix = Operator(gate).data
                expected = np.argmax(np.abs(matrix), axis=0)
                np.testing.assert_array_equal(permutation, expected)
                np.testing.assert_allclose(
                    phases, matrix[expected, np.arange(len(expected))], atol=1e-15, rtol=0
                )
                self.assertEqual(diagonal, bool(np.array_equal(expected, np.arange(len(expected)))))

    def test_pass_does_not_construct_operators(self):
        """Pair and reset proofs use gate semantics without runtime matrix checks."""
        circuits = []
        cancellation = QuantumCircuit(3)
        cancellation.ccx(0, 1, 2)
        cancellation.x(2)
        cancellation.ccx(0, 1, 2)
        circuits.append((cancellation, {}, "ccx"))
        relative = QuantumCircuit(3)
        relative.ccx(0, 1, 2)
        relative.rz(0.37, 2)
        relative.ccx(0, 1, 2)
        circuits.append((relative, {"target": _target()}, "ccx"))
        reset = QuantumCircuit(3)
        reset.reset(0)
        reset.x(0)
        reset.ccx(0, 1, 2)
        circuits.append((reset, {}, "ccx"))
        for circuit, options, removed in circuits:
            dag = circuit_to_dag(circuit)
            with self.subTest(options=options, reset="reset" in circuit.count_ops()):
                with (
                    patch.object(pair_module, "Operator", side_effect=AssertionError, create=True),
                    patch("qiskit.quantum_info.Operator", side_effect=AssertionError),
                ):
                    result = OptimizeToffoliPairs(**options).run(dag)
                self.assertNotIn(removed, result.count_ops())


class TestToffoliNativeCancellation(QiskitTestCase):
    """Check exactness and ownership on CCX-heavy Hadamard circuits."""

    def test_exhausted_search_budget_keeps_exact_cancellation(self):
        """Boolean search exhaustion does not suppress independent exact cancellation."""
        circuit = QuantumCircuit(3, global_phase=0.371)
        circuit.ccx(0, 1, 2)
        circuit.h(0)
        circuit.h(0)
        circuit.rz(0.217, 2)
        circuit.ccx(0, 1, 2)
        optimizer = OptimizeToffoliPairs(target=_target())
        optimizer.cfg["search_work_per_op"] = 0
        with patch.object(pair_module, "_propagate", side_effect=AssertionError):
            result = PassManager(optimizer).run(circuit)
        self.assertEqual(result.count_ops(), {"ccx": 2, "rz": 1})
        np.testing.assert_allclose(
            Operator(result).data, Operator(circuit).data, atol=1e-12, rtol=0
        )

    @staticmethod
    def _nested(custom=False):
        circuit = QuantumCircuit(5, global_phase=0.371)
        for index in range(16):
            circuit.ccx(0, 3, 4)
            circuit.h(0)
            if custom and index == 8:
                circuit.append(_NonstandardH(), [0])
            circuit.ccx(0, 1, 2)
            circuit.ccx(1, 0, 2)
            circuit.h(0)
            circuit.ccx(3, 0, 4)
            for qubit in (1, 2, 3):
                circuit.h(qubit)
                circuit.h(qubit)
        return circuit

    @staticmethod
    def _stable():
        circuit = QuantumCircuit(3, global_phase=0.371)
        for _ in range(64):
            circuit.ccx(0, 1, 2)
            circuit.h(0)
            circuit.h(1)
            circuit.x(0)
            circuit.x(1)
        return circuit

    @staticmethod
    def _cascade():
        circuit = QuantumCircuit(4, global_phase=0.371)
        for _ in range(11):
            for _ in range(3):
                circuit.h(0)
                circuit.ccx(0, 1, 2)
            for _ in range(3):
                circuit.ccx(0, 1, 2)
                circuit.h(0)
            circuit.x(0)
        return circuit

    def test_heavy_nested_pairs_and_permuted_controls(self):
        """Nested pairs with swapped controls preserve the complete raw operator."""
        circuit = self._nested()
        before = Operator(circuit).data
        for options in ({}, {"basis_gates": ["cx", "rz", "sx", "x"]}):
            with self.subTest(options=options):
                result = PassManager(OptimizeToffoliPairs(**options)).run(circuit)
                self.assertLess(sum(result.count_ops().values()), sum(circuit.count_ops().values()))
                np.testing.assert_allclose(Operator(result).data, before, atol=1e-12, rtol=0)

    def test_heavy_circuits_with_initial_zero_configuration(self):
        """Unknown controls preserve the complete operator with either state option."""
        prefix = QuantumCircuit(3, global_phase=-0.13)
        prefix.h(range(3))
        circuit = prefix.compose(self._stable())
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                result = PassManager(
                    OptimizeToffoliPairs(initial_zero=enabled, qubits_initially_zero=True)
                ).run(circuit)
                np.testing.assert_allclose(
                    Operator(result).data, Operator(circuit).data, atol=1e-12, rtol=0
                )

    def test_heavy_circuits_preserve_ownership_and_custom_gates(self):
        """Synthesis-owned CCX and custom H implementations retain their boundaries."""
        circuit = self._nested()
        owned = PassManager(OptimizeToffoliPairs(hls_config=HLSConfig(ccx=[]))).run(circuit)
        self.assertEqual(owned, circuit)
        custom = self._nested(custom=True)
        for options in ({}, {"basis_gates": ["cx", "rz", "sx", "x"]}):
            with self.subTest(options=options):
                result = PassManager(OptimizeToffoliPairs(**options)).run(custom)
                self.assertEqual(
                    sum(isinstance(item.operation, _NonstandardH) for item in result.data), 1
                )
                np.testing.assert_allclose(
                    Operator(result).data, Operator(custom).data, atol=1e-12, rtol=0
                )

    def test_native_no_change_preserves_opaque_definition(self):
        """Speculative expansion is discarded when native cancellation changes nothing."""
        definition = QuantumCircuit(3, name="opaque_heavy_ccx")
        for _ in range(64):
            definition.ccx(0, 1, 2)
            definition.h(0)
            definition.h(1)
            definition.x(0)
            definition.x(1)
        circuit = QuantumCircuit(3)
        circuit.append(definition.to_gate(), circuit.qubits)
        dag = circuit_to_dag(circuit)
        result = OptimizeToffoliPairs(basis_gates=["cx", "rz", "sx", "x"]).run(dag)
        self.assertIs(result, dag)
        self.assertEqual(result.count_ops(), {"opaque_heavy_ccx": 1})

    def test_installed_synthesis_ownership_precedes_native_cancellation(self):
        """An installed CCX synthesis plugin protects its operation ownership."""
        for options in ({}, {"basis_gates": ["cx", "rz", "sx", "x"]}):
            circuit = self._nested()
            dag = circuit_to_dag(circuit)
            before = circuit_to_dag(circuit)
            with self.subTest(options=options):
                with patch.object(
                    pair_module.HighLevelSynthesisPluginManager, "op_names", return_value=["ccx"]
                ):
                    result = OptimizeToffoliPairs(**options).run(dag)
                self.assertIs(result, dag)
                self.assertEqual(result, before)

    def test_presets_run_ordinary_synthesis_and_inverse_cancellation(self):
        """Toffoli search does not suppress later init stages on large circuits."""
        circuit = self._stable()
        target = Target.from_configuration(basis_gates=["h", "x", "cx", "ccx"], num_qubits=3)
        for level in (2, 3):
            for options in ({}, {"target": target}, {"hls_config": HLSConfig()}):
                observed = []
                manager = generate_preset_pass_manager(level, seed_transpiler=11, **options)
                result = manager.init.run(
                    circuit,
                    callback=lambda **kwargs: observed.append(type(kwargs["pass_"]).__name__),
                )
                with self.subTest(level=level, options=options):
                    begin = observed.index("OptimizeToffoliPairs")
                    for name in ("UnitarySynthesis", "HighLevelSynthesis", "BasisTranslator"):
                        self.assertGreater(observed.index(name), begin)
                    self.assertGreater(observed.index("InverseCancellation"), begin)
                    np.testing.assert_allclose(
                        Operator(result).data, Operator(circuit).data, atol=1e-12, rtol=0
                    )

    def test_reused_manager_cancels_second_input(self):
        """A previous Toffoli search cannot suppress cancellation on a new input."""
        from qiskit.transpiler.passes import InverseCancellation

        manager = PassManager(
            [OptimizeToffoliPairs(basis_gates=["h", "x", "cx", "ccx"]), InverseCancellation()]
        )
        manager.run(self._stable())
        circuit = QuantumCircuit(2, global_phase=0.173)
        circuit.cx(0, 1)
        circuit.cx(0, 1)
        result = manager.run(circuit)
        self.assertEqual(result.count_ops(), {})
        np.testing.assert_allclose(
            Operator(result).data, Operator(circuit).data, atol=1e-12, rtol=0
        )

    def test_later_cancellation_remains_exact_on_cascades(self):
        """Residual search work never replaces the ordinary cancellation stage."""
        circuit = self._cascade()
        for level in (2, 3):
            observed = []
            result = generate_preset_pass_manager(level, seed_transpiler=11).run(
                circuit,
                callback=lambda **kwargs: observed.append(type(kwargs["pass_"]).__name__),
            )
            with self.subTest(level=level):
                self.assertIn("InverseCancellation", observed)
                np.testing.assert_allclose(
                    Operator(result).data, Operator(circuit).data, atol=1e-12, rtol=0
                )


class TestToffoliPackedProofs(QiskitTestCase):
    """Compare packed proofs with independently constructed full operators."""

    def test_packed_proofs_match_operators(self):
        rng = np.random.default_rng(20261208)
        for trial in range(64):
            absorbed = []
            for width in (1, 2, 3, 4, 5):
                perm = rng.permutation(1 << width)
                wires = tuple(int(q) for q in rng.choice(6, width, replace=False))
                absorbed.append(((perm, np.ones(len(perm)), False), wires))
            inverse = [
                ((np.argsort(perm), phase, diagonal), wires)
                for (perm, phase, diagonal), wires in reversed(absorbed)
            ]
            for gap in (absorbed, absorbed + inverse):
                circuit = QuantumCircuit(6)
                for (perm, _, _), wires in gap:
                    circuit.append(UnitaryGate(np.eye(len(perm))[:, perm]), wires)
                operator = Operator(circuit).data
                inputs = np.arange(64)
                outputs = np.argmax(operator, axis=0)
                for wires in ((0, 1, 5), (1, 0, 5)):
                    with self.subTest(trial=trial, gap_length=len(gap), wires=wires):
                        a, b, target = wires
                        before = (inputs >> a & 1) * (inputs >> b & 1) + 2 * (inputs >> a & 1) * (
                            inputs >> target & 1
                        )
                        after = (outputs >> a & 1) * (outputs >> b & 1) + 2 * (outputs >> a & 1) * (
                            outputs >> target & 1
                        )
                        self.assertEqual(
                            pair_module._check_diagonal(range(6), gap, wires),
                            bool(np.array_equal(before, after)),
                        )
                        ccx = QuantumCircuit(6)
                        ccx.ccx(*wires)
                        matrix = Operator(ccx).data
                        self.assertEqual(
                            pair_module._ccx_correction(range(6), gap, wires) == (),
                            bool(np.array_equal(matrix @ operator, operator @ matrix)),
                        )


class TestToffoliRepeatedWindows(QiskitTestCase):
    """Repeated intervals retain wire order, gate phases and live rewrites."""

    def test_cancellation_fast_paths_preserve_disjoint_phases(self):
        """Cheap cancellation filtering preserves nested pairs and paired Hadamards."""
        for options in ({}, {"basis_gates": ["cx", "rz", "sx", "x"]}):
            circuit = QuantumCircuit(7)
            circuit.ccx(4, 5, 6)
            circuit.ccx(0, 1, 2)
            circuit.h(0)
            circuit.p(0.37, 3)
            circuit.h(0)
            circuit.x(2)
            circuit.ccx(0, 1, 2)
            circuit.ccx(4, 5, 6)
            sparse = QuantumCircuit(7)
            sparse.ccx(0, 1, 2)
            sparse.ccx(4, 5, 6)
            with self.subTest(options=options):
                result = PassManager(OptimizeToffoliPairs(**options)).run(circuit)
                self.assertNotIn("ccx", result.count_ops())
                self.assertEqual(Operator(result), Operator(circuit))
                dag = circuit_to_dag(sparse)
                self.assertIs(OptimizeToffoliPairs(**options).run(dag), dag)

    def test_cancellation_filter_uses_wire_order(self):
        """Endpoint Hadamards are interpreted in wire order, independent of node ids."""
        for prefix in ("before", "between", "even_between"):
            circuit = QuantumCircuit(3)
            expected = QuantumCircuit(3)
            if prefix == "before":
                circuit.h(0)
                expected.h(0)
            circuit.ccx(0, 1, 2)
            if prefix != "before":
                circuit.h(0)
                if prefix == "even_between":
                    circuit.h(0)
            circuit.ccx(0, 1, 2)
            if prefix == "between":
                expected = circuit.copy()
            for reverse_ids in (False, True):
                for options in ({}, {"basis_gates": ["cx", "rz", "sx", "x"]}):
                    dag = circuit_to_dag(circuit)
                    if reverse_ids:
                        dag = circuit_to_dag(QuantumCircuit(3))
                        for instruction in reversed(circuit.data):
                            dag.apply_operation_front(
                                instruction.operation,
                                [dag.qubits[circuit.find_bit(q).index] for q in instruction.qubits],
                            )
                    with self.subTest(prefix=prefix, reverse_ids=reverse_ids, options=options):
                        self.assertEqual(
                            OptimizeToffoliPairs(**options).run(dag), circuit_to_dag(expected)
                        )

    def test_cancellation_filter_preserves_deletable_endpoints(self):
        """Nested deletions can join H pairs, while a surviving X blocks their reduction."""
        for nested in (False, True):
            circuit = QuantumCircuit(5)
            circuit.ccx(0, 3, 4)
            circuit.h(0)
            if nested:
                circuit.ccx(0, 1, 2)
                circuit.ccx(0, 1, 2)
            else:
                circuit.x(0)
            circuit.h(0)
            circuit.ccx(0, 3, 4)
            expected = circuit.copy()
            if nested:
                expected = QuantumCircuit(5)
                expected.h(0)
                expected.h(0)
            for reverse_ids in (False, True):
                for options in ({}, {"basis_gates": ["cx", "rz", "sx", "x"]}):
                    dag = circuit_to_dag(circuit)
                    if reverse_ids:
                        dag = circuit_to_dag(QuantumCircuit(5))
                        for instruction in reversed(circuit.data):
                            dag.apply_operation_front(
                                instruction.operation,
                                [dag.qubits[circuit.find_bit(q).index] for q in instruction.qubits],
                            )
                    with self.subTest(nested=nested, reverse_ids=reverse_ids, options=options):
                        result = OptimizeToffoliPairs(**options).run(dag)
                        self.assertEqual(result, circuit_to_dag(expected))
                        np.testing.assert_allclose(
                            Operator(dag_to_circuit(result)).data,
                            Operator(circuit).data,
                            atol=1e-12,
                            rtol=0,
                        )

    def test_anchored_custom_hadamard(self):
        """Disjoint custom gates commute, but cannot certify standard H cancellation."""
        for hadamard_pair in (False, True):
            circuit = QuantumCircuit(4)
            circuit.ccx(0, 1, 2)
            circuit.cp(0.37, 3, 2)
            if hadamard_pair:
                circuit.h(0)
            circuit.append(_NonstandardH(), [3])
            if hadamard_pair:
                circuit.h(0)
            circuit.cp(0.29, 3, 2)
            circuit.ccx(0, 1, 2)
            result = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
            with self.subTest(hadamard_pair=hadamard_pair):
                self.assertEqual(result.count_ops().get("rccx"), 2)
                self.assertNotIn("ccx", result.count_ops())
                self.assertEqual(
                    sum(isinstance(item.operation, _NonstandardH) for item in result.data), 1
                )
                self.assertEqual(Operator(result), Operator(circuit))

    def test_many_distinct_target_flips(self):
        """Distinct mutable standard operations retain their semantics across many pairs."""
        circuit = QuantumCircuit(3)
        expected = QuantumCircuit(3)
        for index in range(260):
            gate = XGate().to_mutable()
            gate.name = f"flip_{index}"
            circuit.ccx(0, 1, 2)
            circuit.append(gate, [2])
            circuit.ccx(0, 1, 2)
            expected.append(gate, [2])
        result = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
        self.assertEqual(result, expected)
        self.assertEqual(Operator(result), Operator(circuit))

    def test_rewritten_endpoint_is_not_reused(self):
        """A relative-phase endpoint cannot be selected again as a CCX candidate."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.rz(0.37, 2)
        circuit.ccx(0, 1, 2)
        circuit.rccx(0, 1, 2)
        circuit.ccx(0, 1, 2)
        result = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
        self.assertEqual(result.count_ops(), {"rccx": 3, "ccx": 1, "rz": 1})
        self.assertEqual(Operator(result), Operator(circuit))

    def test_relabelled_windows(self):
        for gap_length in (1, 2, 17):
            for options in ({}, {"basis_gates": ["cx", "rz", "sx", "x"]}, {"target": _target()}):
                circuit = QuantumCircuit(6)
                for wires in ((0, 1, 2, 3), (4, 2, 0, 5), (3, 0, 5, 1)):
                    circuit.ccx(*wires[:3])
                    for _ in range(gap_length):
                        circuit.cx(*wires[2:])
                    circuit.ccx(*wires[:3])
                    circuit.barrier()
                with self.subTest(gap_length=gap_length, options=options):
                    result = PassManager(OptimizeToffoliPairs(**options)).run(circuit)
                    self.assertEqual(Operator(result), Operator(circuit))
                    self.assertEqual(
                        result.count_ops().get("rccx", 0),
                        6 if options and gap_length % 2 else 0,
                    )
                    self.assertEqual(
                        result.count_ops().get("ccx", 0),
                        6 if not options and gap_length % 2 else 0,
                    )
                    self.assertEqual(
                        PassManager(OptimizeToffoliPairs(**options)).run(circuit), result
                    )

    def test_gap_phases_remain_distinct(self):
        circuit = QuantumCircuit(6)
        for angle in (0.37, -0.37, 0.37 + 2 * np.pi):
            for wires in ((0, 1, 2), (4, 2, 5)):
                circuit.ccx(*wires)
                circuit.rz(angle, wires[2])
                circuit.ccx(*wires)
                circuit.barrier()
        result = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
        self.assertEqual(result.count_ops().get("rccx"), 12)
        self.assertEqual(Operator(result), Operator(circuit))

    def test_live_nested_pair_changes(self):
        for relative in (False, True):
            circuit = QuantumCircuit(7)
            circuit.ccx(4, 5, 6)
            circuit.ccx(0, 1, 2)
            if relative:
                circuit.cx(2, 3)
            circuit.ccx(0, 1, 2)
            circuit.ccx(4, 5, 6)
            result = PassManager(OptimizeToffoliPairs(target=_target())).run(circuit)
            with self.subTest(relative=relative):
                self.assertEqual(result.count_ops().get("rccx", 0), 2 if relative else 0)
                self.assertNotIn("ccx", result.count_ops())
                self.assertEqual(Operator(result), Operator(circuit))
        renamed = CCXGate().to_mutable()
        renamed.name = "reset"
        circuit = QuantumCircuit(5)
        circuit.ccx(0, 1, 2)
        circuit.append(renamed, (0, 3, 4))
        circuit.append(renamed, (0, 3, 4))
        circuit.ccx(0, 1, 2)
        result = PassManager(OptimizeToffoliPairs()).run(circuit)
        self.assertEqual(result.size(), 0)
        self.assertEqual(Operator(result), Operator(circuit))

    def test_hadamard_variants(self):
        for wires in ((0, 1, 2), (3, 0, 1)):
            for pair_wires in ((), (wires[0],), (wires[1],), wires[:2]):
                circuit = QuantumCircuit(4)
                circuit.ccx(*wires)
                for qubit in pair_wires:
                    circuit.h(qubit)
                for qubit in pair_wires:
                    circuit.h(qubit)
                circuit.x(wires[2])
                circuit.ccx(*wires)
                result = PassManager(OptimizeToffoliPairs()).run(circuit)
                with self.subTest(wires=wires, pair_wires=pair_wires):
                    self.assertNotIn("ccx", result.count_ops())
                    self.assertEqual(result.count_ops().get("h", 0), 0)
                    self.assertEqual(Operator(result), Operator(circuit))

    def test_blocked_hadamard_windows(self):
        for gap in ("single", "target_x", "control_cx"):
            circuit = QuantumCircuit(4)
            circuit.ccx(0, 1, 2)
            qubit = 0 if gap == "control_cx" else 2
            circuit.h(qubit)
            if gap == "target_x":
                circuit.x(qubit)
            elif gap == "control_cx":
                circuit.cx(qubit, 3)
            if gap != "single":
                circuit.h(qubit)
            circuit.ccx(0, 1, 2)
            with self.subTest(gap=gap):
                result = PassManager(OptimizeToffoliPairs()).run(circuit)
                self.assertEqual(result, circuit)
                self.assertEqual(Operator(result), Operator(circuit))


if __name__ == "__main__":
    unittest.main()
