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

"""Tests of block-pair resynthesis."""

import copy
import io
from itertools import product
from unittest.mock import patch

import numpy as np
from ddt import data, ddt, unpack

from qiskit import QuantumCircuit, qpy
from qiskit.circuit import Gate, Parameter
from qiskit.circuit import library as lib
from qiskit.circuit.library import CXGate, CZGate, UGate, UnitaryGate
from qiskit.circuit.random import random_circuit
from qiskit.converters import circuit_to_dag
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import Operator, random_unitary
from qiskit.transpiler import CouplingMap, PassManager, Target
from qiskit.transpiler import generate_preset_pass_manager as preset
from qiskit.transpiler.passes import CheckGateDirection, ConsolidateBlocks, UnitarySynthesis
from qiskit.transpiler.passes import CheckMap, Optimize1qGatesDecomposition as Optimize1q
from qiskit.transpiler.preset_passmanagers import _block_pairs as bp, common
from qiskit.transpiler.preset_passmanagers._block_pairs import _ResynthesizeBlockPairs as BlockPairs
from qiskit.transpiler.preset_passmanagers.plugin import PassManagerStagePluginManager
from test import QiskitTestCase


def build(gates, qubits=4, phase=0.37):
    """Build tuple-described fixtures while retaining a nonzero global phase by default."""
    qc = QuantumCircuit(qubits, int(qubits > 2), global_phase=phase)
    for gate, wires, *params in gates:
        if isinstance(gate, Gate):
            qc.append(gate, wires)
        else:
            getattr(qc, gate)(*params, *wires)
    return qc


def cx_count(qc):
    """Count CX gates after consolidating and synthesizing into the same comparison basis."""
    basis = ["u", "cx"]
    passes = [ConsolidateBlocks(basis_gates=basis, force_consolidate=True), UnitarySynthesis(basis)]
    return PassManager(passes).run(qc).count_ops().get("cx", 0)


SWAP, C01, C02, C03 = ("swap", (0, 1)), ("cx", (0, 1)), ("cx", (0, 2)), ("cx", (0, 3))
C21, C12, C32, C31 = (("cx", pair) for pair in ((2, 1), (1, 2), (3, 2), (3, 1)))
Z23, Z03, Z02, Z12 = (("cz", pair) for pair in ((2, 3), (0, 3), (0, 2), (1, 2)))
S32, S23 = ("swap", (3, 2)), ("swap", (2, 3))
H0 = ("h", (0,))
RZ, RZ_INV = ("rz", (0,), 0.3), ("rz", (0,), -0.3)
PAIR = (SWAP, C02, C01)
CHAIN = (C21, C12, Z23, C32, C12, S32, Z03, C32, Z03, C01, Z02, Z03, S23, C31, Z12)
TOUCHED = (C01, S23, C02, C01, C02, ("cx", (2, 4)), ("cx", (2, 3)))
ROTATION = UGate(0.2, 0.3, 0.4)


def unitary(gates):
    """Encode a dressed two-qubit fixture without depending on its gate decomposition."""
    return UnitaryGate(Operator(build(gates, 2, 0)))


TURNED_CX = unitary(((ROTATION.inverse(), (0,)), C01, (ROTATION, (0,))))
ROTATED_PAIR = tuple(
    (unitary((("ry", (0,), -0.3), (gate, (0, 1)), ("ry", (0,), 0.3))), wires)
    for gate, wires in PAIR
)
GAPS = {
    "z_gap": PAIR,
    "rotated_axis": ROTATED_PAIR,
    "generic_1q": (SWAP, C02, (ROTATION, (0,)), (TURNED_CX, (0, 3)), (TURNED_CX, (0, 1))),
    "noncontrolled": (SWAP, ("swap", (0, 2)), C01),
    "incompatible": (SWAP, C02, ("cx", (3, 0)), C01),
    "measure": (SWAP, ("measure", (0, 0)), C02, C01),
    "barrier": (SWAP, ("barrier", (0,)), C02, C01),
    "whole_run": (("h", (1,)), SWAP, RZ, C02, RZ_INV, C01, ("h", (1,))),
    "several_runs": (SWAP, C02, C01, C03, C01),
    "free_swaps": (SWAP, C02, SWAP),
    "identity_run": (C01, C01, C02, SWAP, C02, C03, C01),
    "chain": CHAIN,
    "touched_merged": TOUCHED,
    "degenerate": (("h", (0,)), ("iswap", (0, 1)), ("ry", (1,), 0.3), C02, C01),
    "weak_entangler": (SWAP, RZ, ("rzz", (0, 2), 1e-3), RZ_INV, C01),
}
UNMODIFIED = {"noncontrolled", "incompatible", "measure", "barrier"}
GAPS = {name: build(gates, 5 if name == "touched_merged" else 4) for name, gates in GAPS.items()}


DISCRETE, MISSING, FIXED, BOUNDED = (Target(num_qubits=3) for _ in range(4))
for target in (DISCRETE, MISSING):
    target.add_instruction(UGate(*(Parameter(n) for n in "abc")), {(0,): None, (2,): None})
DISCRETE.add_instruction(lib.HGate(), {(1,): None})
DISCRETE.add_instruction(lib.TGate(), {(1,): None})
DISCRETE.add_instruction(CXGate(), {(0, 1): None, (1, 2): None})
MISSING.add_instruction(CXGate(), {(0, 2): None})
FIXED.add_instruction(lib.RZGate(0.5))
BOUNDED.add_instruction(lib.RZGate(Parameter("theta")), angle_bounds=[(-0.5, 0.5)])
for target in (FIXED, BOUNDED):
    target.add_instruction(lib.SXGate())
    target.add_instruction(CXGate())


def entangler(angles, weak=False):
    """Dress Pauli rotations to test generic and single-preserved-axis conjugation maps."""
    dress = (
        (lib.RYGate(0.371), lib.RYGate(-0.419))
        if weak
        else (UGate(0.2, 0.3, 0.4), UGate(-0.7, 0.1, -0.2))
    )
    qc = QuantumCircuit(2, global_phase=0.37)
    for wire, gate in enumerate(dress):
        qc.append(gate.inverse() if weak else gate, [wire])
    for gate, angle in zip((qc.rxx, qc.ryy, qc.rzz), angles):
        gate(angle, 0, 1)
    after = dress if weak else (UGate(1.1, -0.5, 0.6), UGate(0.4, 0.9, -1.3))
    for wire, gate in enumerate(after):
        qc.append(gate, [wire])
    return Operator(qc).data


# Issue 17443 matrices have dominant entries of magnitude 0.5 differing in their last bits.
# Hex preserves the exact complex128 bits needed to reproduce the decomposer's miscount.
CAPTURED_MATRICES = (
    np.frombuffer(
        bytes.fromhex(
            "040000000000e03f010000000000e03f010000000000e0bf040000000000e03f"
            "0000000000000000000000000000000000000000000000000000000000000000"
            "0000000000000000000000000000000000000000000000000000000000000000"
            "040000000000e03f010000000000e03f010000000000e0bf040000000000e03f"
            "0000000000000000000000000000000000000000000000000000000000000000"
            "010000000000e0bf040000000000e03f040000000000e03f010000000000e03f"
            "010000000000e03f040000000000e0bf040000000000e0bf010000000000e0bf"
            "0000000000000000000000000000000000000000000000000000000000000000"
        ),
        dtype="<c16",
    ).reshape(4, 4),
    np.frombuffer(
        bytes.fromhex(
            "040000000000d0bb010000000000d0bb010000000000d0bb040000000000d03b"
            "040000000000e03f010000000000e03f010000000000e0bf040000000000e03f"
            "040000000000e0bf010000000000e0bf010000000000e03f040000000000e0bf"
            "040000000000d0bb010000000000d0bb010000000000d0bb040000000000d03b"
            "010000000000e0bf040000000000e03f040000000000e03f010000000000e03f"
            "010000000000d0bb040000000000d03b040000000000d0bb010000000000d0bb"
            "010000000000d03b040000000000d0bb040000000000d03b010000000000d03b"
            "010000000000e0bf040000000000e03f040000000000e03f010000000000e03f"
        ),
        dtype="<c16",
    ).reshape(4, 4),
)


@ddt
class TestResynthesizeBlockPairs(QiskitTestCase):
    def setUp(self):
        """Initialize the reusable pass and its property set before each test."""
        super().setUp()
        self.pass_ = BlockPairs()
        self.pass_(QuantumCircuit(2))

    @data(
        *product(tuple(n for n in GAPS if n != "weak_entangler"), ("cx", "cz", "ecr")),
        ("weak_entangler", "cx"),
    )
    @unpack
    def test_gaps(self, name, basis):
        """Test that gap rewrites preserve operators and reduce counts only in eligible cases."""
        qc = GAPS[name].copy()
        target = GenericBackendV2(qc.num_qubits, basis_gates=["u", basis], seed=1).target
        translated = UnitarySynthesis(["u", basis], target=target)(qc)
        out = BlockPairs(target=target)(translated)
        coherent = [circuit.copy() for circuit in (qc, translated, out)]
        for circuit in coherent:
            circuit.data = [item for item in circuit.data if item.operation.name != "measure"]
        self.assertEqual(Operator(coherent[2]), Operator(coherent[0]))
        before, after = (cx_count(circuit) for circuit in coherent[1:])
        self.assertLessEqual(after, before)
        if name in UNMODIFIED:
            self.assertEqual(out, translated)
        elif name != "degenerate":
            self.assertLess(after, before)
            self.assertNotIn("unitary", out.count_ops())
        if name in ("identity_run", "several_runs"):
            blocks, _ = bp._collect_units(circuit_to_dag(translated))
            self.assertEqual(sum(b.wires == (0, 1) for b in blocks), 3)

    def test_recover_identity_run(self):
        # The initial CX; CX vanishes from the consolidation copy. Its pair must still
        # expose the later SWAP and CX blocks, with the original gaps between them.
        qc = GAPS["identity_run"].copy()
        out = BlockPairs(basis_gates=["u", "cx"])(qc)
        self.assertLess(cx_count(out), cx_count(qc))
        self.assertLessEqual(np.linalg.norm(Operator(out).data - Operator(qc).data, ord=2), 1e-9)

    def test_recover_near_identity_run(self):
        # Retain a removed, nonzero gap on reversed wires instead of erasing its action.
        qc = build((("cz", (0, 1)), ("rxx", (2, 0), 1e-13), ("cz", (0, 1))), 3)
        blocks, lines = bp._collect_units(circuit_to_dag(qc))
        gap = next(block for block in blocks if block.wires == (0, 2))
        pair = [block for block in blocks if block.wires == (0, 1)]
        self.assertEqual(len(pair), 2)
        self.assertGreater(np.max(np.abs(gap.matrix - np.eye(4))), 1e-14)
        self.assertEqual(lines[0][pair[0].at[0] + 1 : pair[1].at[0]], [gap])
        out = BlockPairs(basis_gates=["u", "cx"])(qc)
        self.assertLessEqual(np.linalg.norm(Operator(out).data - Operator(qc).data, ord=2), 1e-9)

    def test_captured_matrices(self):
        """Test that last-bit matrix perturbations cannot bypass synthesis verification."""
        outputs = []
        # Matrices from https://github.com/Qiskit/qiskit/issues/17443 differ by -i YY.
        # The decomposer reports 2 and 0 basis gates, but both matrices need 2 CX gates.
        for name, matrix in zip(("unperturbed", "perturbed"), CAPTURED_MATRICES):
            key = matrix.tobytes()
            self.assertEqual((self.pass_._cost(key, matrix), bp._bound(matrix)), (2, 2))
            self.assertTrue(self.pass_._certified(key, matrix))
            prefix = (("y", (0,)), ("y", (1,))) if name == "perturbed" else ()
            qc = build((*prefix, (UnitaryGate(matrix), (0, 1)), C02, C01), 3)
            qc.global_phase += np.pi / 2 if prefix else 0
            out = BlockPairs(basis_gates=["u", "cx"])(qc)
            self.assertEqual(Operator(out), Operator(qc))
            outputs.append(out)
        self.assertEqual(outputs[0].num_nonlocal_gates(), outputs[1].num_nonlocal_gates())
        self.assertEqual(Operator(outputs[0]), Operator(outputs[1]))

    @data(*product(("current", "candidate"), (0, 1)))
    @unpack
    def test_inexact_synthesis(self, kind, index):
        """Test that inexact synthesis rejects original blocks or skips candidate matrices."""
        qc = GAPS["z_gap"].copy()
        first, second = bp._SWAP, CXGate().to_matrix()
        matrices = (first, second) if kind == "current" else (second @ first, second @ second)
        rejected, decompose = matrices[index], bp._DECOMPOSER
        invalid = circuit_to_dag(build((("x", (0,)),), 2, phase=0))
        refused = []

        def synthesis(matrix, use_dag):
            # The tolerance identifies the matrix that this mock must refuse.
            refused.append(bool(np.abs(matrix - rejected).max() < 1e-12))
            return invalid if refused[-1] else decompose(matrix, use_dag=use_dag)

        with patch.object(bp, "_DECOMPOSER", side_effect=synthesis):
            out = self.pass_(qc)
        self.assertIn(True, refused)
        if kind == "current":
            self.assertEqual(out, qc)
        else:
            # Skip the refused candidate; other CX-equivalent gates can still lower the count.
            for item in out.data:
                if item.operation.name == "unitary":
                    # Use the mock's identification tolerance to exclude the refused matrix.
                    self.assertGreaterEqual(
                        np.abs(item.operation.to_matrix() - rejected).max(), 1e-12
                    )
            self.assertEqual(Operator(out), Operator(qc))
            self.assertLess(cx_count(out), cx_count(qc))

    @data(
        *(("weak", (0, 0, angle), 1) for angle in (0.2, 1e-3, 1e-5, 1e-7)),
        ("local", (0, 0, 0), 3),
        ("noncontrolled", (0.4, 0.5, 0.6), 0),
        ("two_near_axes", (0.4 * bp._COMMUTE_ATOL,) * 2, 0),
    )
    @unpack
    def test_kept_axes(self, kind, angles, count):
        """Test that conjugation preserves the expected orthonormal Pauli axes."""
        weak = kind == "weak"
        matrix = entangler(angles, weak)
        maps = bp._axis_maps(matrix[None])
        for slot, rotation in enumerate((0.371, -0.419)):
            state = bp._step(bp._FREE, *(part[0, slot] for part in maps))
            self.assertEqual(0 if state is None else state[1].shape[1], count)
            if not count:
                continue
            before, after = state[1].T, state[2].T
            for axes in (before, after):
                # Orthonormal axes should differ from exact inner products only by round-off.
                np.testing.assert_allclose(axes @ axes.T, np.eye(count), atol=1e-14, rtol=0)
                if weak:
                    expected = np.array([np.sin(rotation), 0, np.cos(rotation)])
                    # Ignore the axis sign; SVD vectors can choose either orientation.
                    self.assertAlmostEqual(abs(axes[0] @ expected), 1, places=12)
            probes = bp._OWN[slot]
            source, projected = ((axes @ probes).reshape(count, 4, 4) for axes in (before, after))
            residual = matrix @ source @ matrix.conj().T - projected
            self.assertLessEqual(np.linalg.norm(residual), bp._COMMUTE_ATOL)

    @data(
        (0, 0, 0, 0),
        (np.pi / 4, 0, 0, 1),
        (0.3, 0.2, 0, 2),
        (np.pi / 4, np.pi / 4, 0, 2),
        (0.3, 0.2, 1e-9, 2),
        (0.3, 0.2, 0.1, 3),
        (np.pi / 4, 0.2, 0.1, 3),
        (np.pi / 4, np.pi / 4, np.pi / 4, 3),
    )
    def test_invariant_bound(self, case):
        """Test that invariant bounds do not exceed verified synthesis CX counts."""
        matrix = entangler(tuple(-2 * angle for angle in case[:3]))
        self.assertEqual(bp._bound(matrix), case[3])
        if self.pass_._certified(matrix.tobytes(), matrix):
            self.assertLessEqual(case[3], self.pass_._cost(matrix.tobytes(), matrix))

    def test_natural_inexact_synthesis(self):
        """Test that a naturally undercounted small rotation fails synthesis verification."""
        qc = QuantumCircuit(2)
        qc.rzz(1e-7, 0, 1)
        matrix = Operator(qc).data
        key = matrix.tobytes()
        self.assertEqual(self.pass_._cost(key, matrix), 0)
        self.assertFalse(self.pass_._certified(key, matrix))

    def test_control_flow_boundary(self):
        """Test that control flow stops a rewrite that an ordinary gap permits."""
        qc = build((SWAP,), 3)
        with qc.if_test((qc.clbits[0], 1)) as otherwise:
            qc.x(0)
        with otherwise:
            qc.z(0)
        qc.cx(0, 2)
        qc.cx(0, 1)
        self.assertEqual(self.pass_(qc), qc)
        twin = build(PAIR, 3)
        out = self.pass_(twin)
        self.assertLess(cx_count(out), cx_count(twin))
        self.assertEqual(Operator(out), Operator(twin))

    def test_parameter_boundary(self):
        """Test that an unbound parameter stops a rewrite and remains in the output."""
        theta = Parameter("theta")
        qc = build((SWAP, ("rz", (0,), theta), C02, C01), 3)
        out = self.pass_(qc)
        self.assertEqual(out, qc)
        self.assertEqual(out.parameters, {theta})
        self.assertEqual(
            Operator(out.assign_parameters({theta: 0.2})),
            Operator(qc.assign_parameters({theta: 0.2})),
        )
        twin = build(PAIR, 3)
        self.assertLess(cx_count(self.pass_(twin)), cx_count(twin))

    def test_bound_skips_synthesis(self):
        """Test that a lower bound rules out an improvement before synthesis is called."""
        qc = QuantumCircuit(3)
        qc.unitary(random_unitary(4, seed=1), [0, 1])
        qc.rzz(0.4, 1, 2)
        qc.unitary(random_unitary(4, seed=2), [0, 1])
        with patch.object(bp, "_DECOMPOSER", side_effect=AssertionError("Unnecessary synthesis")):
            self.assertEqual(self.pass_(qc), qc)

    @data("opaque", "no_direction", "after_local")
    def test_blocked_gap(self, kind):
        """Test that an unsupported or axis-blocking gap prevents synthesis."""
        # The gap has no supported preserved axis on qubit 0, so no synthesis is needed.
        blocker = (
            Gate("custom", 2, []) if kind == "opaque" else UnitaryGate(entangler((0.4, 0.5, 0.6)))
        )
        local = ((UnitaryGate(entangler((0, 0, 0))), (0, 3)),) if kind == "after_local" else ()
        qc = build((SWAP, *local, (blocker, (0, 2)), C01))
        with patch.object(bp, "_DECOMPOSER", side_effect=AssertionError("Unnecessary synthesis")):
            self.assertEqual(self.pass_(qc), qc)

    @data(*product((1, 2), (False, True)))
    @unpack
    def test_custom_gate(self, width, defined):
        """Test that unsupported gates remain unchanged even when they have definitions."""
        gate = Gate("custom", width, [])
        if defined:
            gate = build((("x", (0,)),), width, phase=0).to_gate()
        qc = build((), 3)
        qc.append(gate, [1] if width == 1 else [0, 1])
        qc.unitary(CZGate().to_matrix(), [0, 1])
        qc.cx(1, 2)
        qc.cz(0, 1)
        out = self.pass_(qc)
        self.assertEqual(out, qc)
        if defined:
            self.assertEqual(Operator(out), Operator(qc))

    @data(None, ("u", "cx"))
    def test_requeues(self, basis):
        """Test that rewritten blocks are retried without recollecting the circuit."""
        qc = GAPS["touched_merged"].copy()
        with (
            patch.object(bp, "_collect_units", wraps=bp._collect_units) as collect,
            patch.object(Optimize1q, "run", autospec=True, side_effect=Optimize1q.run) as optimize,
        ):
            out = BlockPairs(basis_gates=None if basis is None else list(basis))(qc)
        self.assertEqual((collect.call_count, optimize.call_count), (1, int(basis is not None)))
        self.assertEqual(Operator(out), Operator(qc))
        self.assertEqual(cx_count(out), 3)

    @data(bp._MAX_GAP, bp._MAX_GAP + 1)
    def test_gap_limit(self, length):
        """Test that the gap bound includes its endpoint and rejects the next larger gap."""
        qc = build((SWAP, *(("cx", (0, 2 + i % 2)) for i in range(length)), C01))
        original = self.pass_._improve

        def improve(block, partner):
            return original(block, partner) if block.wires == (0, 1) else False

        with patch.object(self.pass_, "_improve", side_effect=improve):
            out = self.pass_(qc)
        self.assertEqual(Operator(out), Operator(qc))
        if length == bp._MAX_GAP:
            self.assertLess(cx_count(out), cx_count(qc))
        else:
            self.assertEqual(out, qc)

    def test_custom_gate_on_shared_wire(self):
        """Test that an unsupported gate excludes only its own qubit pair."""
        # An unsupported gate excludes its own qubit pair only: (0, 1) can be rewritten
        # although qubit 0 also carries the custom gate.
        custom = build((("cz", (0, 1)),), 2, phase=0).to_gate()
        custom.name = "custom"
        pair = (C01, ("rz", (1,), 0.3), C01, Z02, C01, ("rz", (1,), 0.5), C01)
        qc = build(((custom, (0, 4)), ("barrier", (0, 1, 2, 3, 4)), *pair), 5)
        out = BlockPairs(basis_gates=["u", "cx"])(qc)
        self.assertEqual(out.count_ops()["custom"], 1)
        self.assertEqual(
            (cx_count(qc.decompose("custom")), cx_count(out.decompose("custom"))), (6, 4)
        )
        self.assertEqual(Operator(out), Operator(qc))

    def test_deterministic(self):
        """Test that fresh and reused passes produce identical first-run outputs."""
        qc = GAPS["chain"].copy()
        reused = BlockPairs(basis_gates=["u", "cx"])
        outputs = [reused(qc), reused(qc), BlockPairs(basis_gates=["u", "cx"])(qc)]
        self.assertLess(cx_count(outputs[0]), cx_count(qc))
        for out in outputs[1:]:
            self.assertEqual(
                (out.data, out.global_phase), (outputs[0].data, outputs[0].global_phase)
            )
        again = reused(outputs[0])
        self.assertEqual(Operator(again), Operator(qc))
        self.assertLessEqual(cx_count(again), cx_count(outputs[0]))

    @data(False, True)
    def test_bound_integer_cleanup(self, control_flow):
        """A bound integer angle from QPY v16 must not reach the native cleanup panic."""
        angle = Parameter("angle")
        qc = build(PAIR)
        if control_flow:
            with qc.if_test((qc.clbits[0], True)):
                qc.rz(angle.bind({angle: 1}), 3)
        else:
            qc.rz(angle.bind({angle: 1}), 3)
        buffer = io.BytesIO()
        qpy.dump(qc, buffer, version=16)
        buffer.seek(0)
        loaded = qpy.load(buffer)[0]
        # PyO3's PanicException derives directly from BaseException. Force the old path
        # to reproduce the crash, then verify that the matrix guard avoids that path.
        with patch.object(bp, "_can_optimize_1q", return_value=True):
            with self.assertRaisesRegex(
                BaseException, "collect_1q_runs only collects gates that can produce a matrix"
            ):
                BlockPairs(basis_gates=["u", "cx"])(loaded)
        out = BlockPairs(basis_gates=["u", "cx"])(loaded)
        self.assertNotIn("swap", out.count_ops())
        if control_flow:
            self.assertEqual(
                out.get_instructions("if_else")[0].operation.blocks,
                loaded.get_instructions("if_else")[0].operation.blocks,
            )
        else:
            self.assertEqual(Operator(out), Operator(qc))

    @data(False, True)
    def test_bound_integer_inside_run(self, has_unitary):
        """Unread QPY integer angles cannot be recovered or silently omitted."""
        angle = Parameter("angle")
        qc = QuantumCircuit(5)
        qc.swap(0, 1)
        if has_unitary:
            qc.unitary(Operator(lib.CXGate()).data, [0, 1])
        qc.rz(angle.bind({angle: 1}), 0)
        qc.cx(0, 2)
        qc.cx(0, 1)
        qc.swap(3, 4)
        qc.cx(2, 3)
        qc.cx(3, 4)
        buffer = io.BytesIO()
        qpy.dump(qc, buffer, version=16)
        buffer.seek(0)
        loaded = qpy.load(buffer)[0]
        out = BlockPairs(basis_gates=["u", "cx"])(loaded)
        self.assertEqual(Operator(out), Operator(qc))
        self.assertEqual(out.count_ops().get("rz"), 1)
        self.assertEqual(
            [
                (item.operation.params, item.qubits)
                for item in out.data
                if item.operation.name == "rz"
            ],
            [
                (item.operation.params, item.qubits)
                for item in loaded.data
                if item.operation.name == "rz"
            ],
        )

    def test_classification_chunks(self):
        """Chunking and deferred classification preserve operation and phase bytes."""
        qc = GAPS["chain"].copy()
        expected = BlockPairs(basis_gates=["u", "cx"])(qc)
        original = bp._axis_maps
        with (
            patch.object(bp, "_CLASSIFY_CHUNK", 2),
            patch.object(bp, "_axis_maps", wraps=original) as classify,
        ):
            out = BlockPairs(basis_gates=["u", "cx"])(qc)
        self.assertGreater(classify.call_count, 1)
        self.assertTrue(all(len(call.args[0]) <= 2 for call in classify.call_args_list))
        self.assertEqual((out.data, out.global_phase), (expected.data, expected.global_phase))

    @data("_classify", "_improve", "_write_back", "cleanup")
    def test_exception_releases_caches(self, stage):
        """Failures during search or write-back release retained circuit data."""
        pass_ = BlockPairs(basis_gates=["u", "cx"])
        qc = GAPS["chain"].copy()
        if stage == "_write_back":
            owner, name = bp, stage
        elif stage == "cleanup":
            owner, name = pass_._optimize_1q, "run"
        else:
            owner, name = pass_, stage
        with patch.object(owner, name, side_effect=RuntimeError("injected failure")):
            with self.assertRaisesRegex(RuntimeError, "injected failure"):
                pass_(qc)
        for name in (
            "_maps_of",
            "_step_of",
            "_rewrite_of",
            "_synthesis_of",
            "_helpers_of",
            "_pending",
        ):
            self.assertFalse(getattr(pass_, name))
        self.assertIsNone(pass_._sequences)
        self.assertIsNone(pass_._degree)
        out = pass_(qc)
        expected = BlockPairs(basis_gates=["u", "cx"])(qc)
        self.assertEqual((out.data, out.global_phase), (expected.data, expected.global_phase))

    def test_tilted_start(self):
        """Test that a preserved axis outside X, Y and Z still permits a rewrite."""
        # The gap preserves one Pauli axis outside X, Y and Z at its start.
        lam2, theta, lam1 = 0.37, 0.81, -1.2
        y, z = lib.YGate().to_matrix(), lib.ZGate().to_matrix()
        before = lib.RZGate(-lam2).to_matrix() @ y @ lib.RZGate(lam2).to_matrix()
        after = lib.RZGate(lam1).to_matrix() @ y @ lib.RZGate(-lam1).to_matrix()

        def helper(a, b):
            a, b = np.kron(np.eye(2), a), np.kron(b, np.eye(2))
            return UnitaryGate((np.eye(4) + a + b - a @ b) / 2)

        gap = (C02, ("rz", (0,), lam2), ("ry", (0,), theta), ("rz", (0,), lam1), C02)
        qc = build(((helper(before, z), (0, 1)), *gap, (helper(after, z), (0, 1))), 3)
        out = BlockPairs(basis_gates=["u", "cx"])(qc)
        self.assertEqual((cx_count(qc), cx_count(out)), (4, 2))
        self.assertEqual(Operator(out), Operator(qc))

    def test_removed_run(self):
        """Test that a nonidentity run removed on the copy still blocks crossing its qubits."""
        # ConsolidateBlocks removes RXX (infidelity 5e-14) only from its copy; the original
        # rotation must still block crossing because it exceeds the entrywise identity tolerance.
        witness = (("cz", (0, 1)), ("rxx", (0, 2), -5e-7), ("cz", (0, 1)))
        qc = build(witness, 3)
        self.assertEqual(self.pass_(qc), qc)
        qc = build((*witness, ("swap", (3, 4)), ("cx", (3, 5)), ("cx", (3, 4))), 6)
        out = self.pass_(qc)
        self.assertEqual(out.count_ops()["cz"], 2)
        self.assertLess(cx_count(out), cx_count(qc))
        np.testing.assert_allclose(Operator(out).data, Operator(qc).data, rtol=0, atol=1e-9)

    @data((None, True), (1e-12, False), (2e-15, True))
    @unpack
    def test_removed_run_boundary(self, angle, rewritten):
        """Test that crossing removed runs respects the entrywise identity tolerance."""
        # ConsolidateBlocks removes the cancelling CX pair or RXX(angle) from its copy.
        # For these small angles, RXX differs from identity by about angle / 2 per entry,
        # distinguishing a harmless removal from one that must stop the search.
        gap = (C02, C02) if angle is None else (("rxx", (0, 2), angle),)
        qc = build((("cz", (0, 1)), *gap, ("cz", (0, 1))), 3)
        out = self.pass_(qc)
        if not rewritten:
            self.assertEqual(out, qc)
            return
        self.assertLess(cx_count(out), cx_count(qc))
        np.testing.assert_allclose(Operator(out).data, Operator(qc).data, rtol=0, atol=1e-9)

    def test_collection_shallow_copy(self):
        """Scratch consolidation preserves original node IDs, operations and bodies."""
        qc = GAPS["chain"].copy()
        qc.metadata = {"nested": [1, 2]}
        with qc.if_test((qc.clbits[0], True)):
            qc.cx(0, 1)
            qc.cx(0, 1)
        dag = circuit_to_dag(qc)
        original = copy.deepcopy(dag)
        nodes = [(node._node_id, node.op) for node in dag.topological_op_nodes()]
        blocks, _ = bp._collect_units(dag)
        self.assertTrue(blocks)
        self.assertEqual(dag, original)
        self.assertEqual([(node._node_id, node.op) for node in dag.topological_op_nodes()], nodes)
        for block in blocks:
            for node_id in block.ids:
                self.assertEqual(dag.node(node_id)._node_id, node_id)

    def test_unread_pair_without_supported_runs(self):
        """An unread pair with a retained unitary has no supported-run lookup."""
        qc = QuantumCircuit(5)
        qc.unitary(np.eye(4), [3, 4])
        custom = Gate("custom", 2, [])
        qc.append(custom, [3, 4])
        qc.swap(0, 1)
        qc.cx(0, 2)
        qc.cx(0, 1)
        out = BlockPairs(basis_gates=["u", "cx"])(qc)
        self.assertEqual(out.get_instructions("custom")[0].operation, custom)
        self.assertNotIn("swap", out.count_ops())

    def test_custom_gate_named_unitary(self):
        """A custom gate named unitary stays opaque beside a rewriteable pair."""
        qc = build(PAIR, 5)
        custom = Gate("unitary", 2, [])
        qc.append(custom, [3, 4])
        out = BlockPairs(basis_gates=["u", "cx"])(qc)
        self.assertEqual(out.get_instructions("unitary")[0].operation, custom)
        self.assertNotIn("swap", out.count_ops())

    def test_idle(self):
        """Test that no rewrite returns the same DAG and preserves collection properties."""
        dag = circuit_to_dag(GAPS["barrier"].copy())
        original, sentinel = copy.deepcopy(dag), object()
        self.pass_.property_set["block_list"] = self.pass_.property_set["run_list"] = sentinel
        self.assertIs(self.pass_.run(dag), dag)
        self.assertEqual(dag, original)
        for name in ("block_list", "run_list"):
            self.assertIs(self.pass_.property_set[name], sentinel)

    @data(*product((2, 3), (None, "cx", "cz", "ecr")))
    @unpack
    def test_preset(self, level, basis):
        """Test that presets run the pass once and preserve operators, layout and gate direction."""
        qc = GAPS["chain"].copy() if basis else build((H0, C01, ("rz", (1,), 0.3), C12), 3)
        line = CouplingMap.from_line(qc.num_qubits, bidirectional=False)
        backend = GenericBackendV2(qc.num_qubits, ["u", basis or "cx"], coupling_map=line, seed=1)
        target = backend.target
        manager = preset(
            level, target=target, seed_transpiler=11, initial_layout=None if basis else [0, 1, 2]
        )
        trace = []
        out = manager.run(qc, callback=lambda **kw: trace.append(kw["pass_"].name()))
        self.assertEqual(trace.count("_ResynthesizeBlockPairs"), 1)
        self.assertNotIn("CommutativeCancellation", trace[trace.index("_ResynthesizeBlockPairs") :])
        manager.post_optimization = None
        stock = manager.run(qc)
        expected = stock
        if basis:
            expected = BlockPairs(target=target, basis_gates=list(target.operation_names))(stock)
        self.assertEqual(out.data, expected.data)
        # The phase is a sum over the rewritten blocks in node order, which differs between the
        # DAG inside the pipeline and the one rebuilt from ``stock``: allow round-off.
        self.assertLess(
            abs(np.exp(1j * out.global_phase) - np.exp(1j * expected.global_phase)), 1e-12
        )
        self.assertEqual(Operator.from_circuit(out), Operator(qc))
        self.assertLessEqual(out.num_nonlocal_gates(), stock.num_nonlocal_gates())
        self.assertNotIn("unitary", out.count_ops())
        checks = PassManager([CheckMap(target), CheckGateDirection(None, target)])
        checks.run(out)
        self.assertTrue(checks.property_set["is_swap_mapped"])
        self.assertTrue(checks.property_set["is_direction_mapped"])

    @data(
        {"optimization_level": 1},
        {"basis_gates": ["u", "cz", "rzz"]},
        {"unitary_synthesis_method": "sk"},
        {"translation_method": "external"},
        {"basis_gates": ["sx", "x", "cx"]},
        *[{"approximation_degree": degree} for degree in (0.0, 0.9)],
        {"optimization_level": 2, "approximation_degree": 0.9},
        {"target": DISCRETE},
        {"target": MISSING, "optimization_level": 2},
        {"target": MISSING},
        {"target": FIXED},
        {"target": BOUNDED},
        {"optimization_method": "external"},
    )
    def test_disabled(self, config):
        """Test that unsupported preset configurations omit post-optimization."""
        basis = None if "target" in config else ["u", "cx"]
        with (
            patch.object(
                PassManagerStagePluginManager, "get_passmanager_stage", return_value=PassManager()
            ),
            patch.object(
                common,
                "_generate_block_pair_post_optimization",
                wraps=common._generate_block_pair_post_optimization,
            ) as gate,
        ):
            manager = preset(**{"optimization_level": 3, "basis_gates": basis, **config})
        self.assertEqual(gate.call_count, int(config.get("optimization_level", 3) >= 2))
        self.assertIsNone(manager.post_optimization)

    @data(4, 5, 6)
    def test_routed(self, qubits):
        """Test that post-routing rewrites preserve the physical circuit operator."""
        qc = random_circuit(qubits, 10, max_operands=2, seed=120 + qubits)
        qc.global_phase = 0.37
        coupling = CouplingMap.from_line(qubits)
        manager = preset(2, basis_gates=["u", "cx"], coupling_map=coupling, seed_transpiler=11)
        manager.post_optimization = None
        routed = manager.run(qc)
        out = BlockPairs(basis_gates=["u", "cx"])(routed)
        self.assertEqual(Operator(out), Operator(routed))
        self.assertEqual(Operator.from_circuit(routed), Operator(qc))
        self.assertLessEqual(out.num_nonlocal_gates(), routed.num_nonlocal_gates())
        self.assertNotIn("unitary", out.count_ops())
