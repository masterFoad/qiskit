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

"""Optimization of Toffoli pairs."""

from __future__ import annotations

from qiskit._accelerate.optimize_toffoli_pairs import optimize_toffoli_pairs
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler.basepasses import TransformationPass
from qiskit.transpiler.target import Target


class OptimizeToffoliPairs(TransformationPass):
    """An optimization for Toffoli pairs with the same controls and target.

    The pass checks whether it can remove both gates or replace the pair with a
    single CX gate after the intervening X, CX, CCX, and diagonal gates.
    It can also replace both with relative-phase Toffoli gates (:class:`.RCCXGate`)
    when their phases cancel, for example around a diagonal gate on the target.
    All three rules preserve global phase. The pass skips control-flow bodies.

    Run this pass before you decompose Toffoli gates. Check that your pipeline can
    translate the replacement gates. For example, add the pass to the ``pre_init``
    stage of a preset pass manager.

    .. code-block:: python

        from qiskit.transpiler import PassManager, generate_preset_pass_manager
        from qiskit.transpiler.passes import OptimizeToffoliPairs

        pm = generate_preset_pass_manager(optimization_level=2, basis_gates=["cx", "h", "t", "tdg"])
        if pm.pre_init is None:
            pm.pre_init = PassManager()
        pm.pre_init.append(OptimizeToffoliPairs())
    """

    def __init__(
        self,
        basis_gates: list[str] | None = None,
        target: Target | None = None,
        *,
        max_gap: int = 1024,
        max_candidates: int = 2,
        max_qubits: int = 12,
    ):
        """
        Args:
            basis_gates: The names of the basis gates. If the basis includes ``ccx``,
                the pass skips the relative-phase rule.
            target: Use the target's operation names in place of ``basis_gates``.
            max_gap: Maximum number of operations to visit for each candidate pair and rule.
            max_candidates: Maximum number of earlier unmatched Toffoli gates to try
                for each pair of controls and target.
            max_qubits: Maximum number of qubits to track for each candidate pair and
                rule, including the Toffoli qubits. The comparison cost is exponential
                in this number.

        Raises:
            ValueError: A search limit is negative.
        """
        super().__init__()
        if min(max_gap, max_candidates, max_qubits) < 0:
            raise ValueError(
                f"Expected nonnegative limits. Got {max_gap=}, {max_candidates=}, {max_qubits=}."
            )
        if target is not None:
            basis_gates = target.operation_names
        self._use_rccx = "ccx" not in (basis_gates or ())
        self._max_gap = max_gap
        self._max_candidates = max_candidates
        self._max_qubits = max_qubits

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        """Optimize Toffoli pairs in ``dag``."""
        optimize_toffoli_pairs(
            dag, self._use_rccx, self._max_gap, self._max_candidates, self._max_qubits
        )
        return dag
