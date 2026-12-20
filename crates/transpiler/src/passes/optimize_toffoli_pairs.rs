// This code is part of Qiskit.
//
// (C) Copyright IBM 2026.
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

use std::collections::{BTreeMap, VecDeque};

use hashbrown::HashMap;
use pyo3::prelude::*;
use rustworkx_core::petgraph::Outgoing;
use rustworkx_core::petgraph::stable_graph::NodeIndex;
use rustworkx_core::petgraph::visit::{EdgeRef, NodeIndexable};
use smallvec::SmallVec;

use qiskit_circuit::dag_circuit::{DAGCircuit, DAGError, NodeType, PyDAGCircuit, Wire};
use qiskit_circuit::operations::StandardGate;
use qiskit_circuit::packed_instruction::PackedInstruction;
use qiskit_circuit::{BlocksMode, Qubit, VarsMode};
use qiskit_util::IndexSet;

use super::common::DIAGONAL_GATES;

#[derive(Clone, Copy)]
enum Replacement {
    Remove,
    Cx([Qubit; 2]),
    Rccx([Qubit; 3]),
}

impl Replacement {
    fn gate(&self) -> Option<(StandardGate, &[Qubit])> {
        match self {
            Self::Remove => None,
            Self::Cx(qargs) => Some((StandardGate::CX, qargs)),
            Self::Rccx(qargs) => Some((StandardGate::RCCX, qargs)),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Rule {
    Permutation,
    RelativePhase,
}

/// State shared by all candidate pairs in the DAG.
struct Search<'a> {
    dag: &'a DAGCircuit,
    depth: Vec<usize>,
    replacements: HashMap<NodeIndex, Replacement>,
    max_gap: usize,
    max_qubits: usize,
}

/// State for the walk between two candidate CCX gates.
struct Gap {
    pair_qubits: [Qubit; 3],
    rule: Rule,
    tracked: IndexSet<Qubit>,
    actions: Vec<Action>,
    pending: BTreeMap<(usize, NodeIndex), Visit>,
    remaining_visits: usize,
}

/// How the walk treats a node in the gap.
enum Visit {
    /// Record the gate and follow the tracked qubits.
    TrackQubits,
    /// Run the gate after the pair, and check that no path from it reaches the second CCX.
    CheckDependency,
}

/// A step of the basis-state comparison. Qubits are indices into [`Gap::tracked`].
enum Action {
    /// An X on the last qubit, controlled on the others.
    Flip(SmallVec<[usize; 3]>),
    /// A diagonal gate on a qubit. The qubit must have the same value with and without the pair.
    CheckPhase(usize),
}

impl Search<'_> {
    /// Record operation depths and collect CCX gates in layer order.
    fn collect_toffolis(&mut self) -> Vec<(NodeIndex, [Qubit; 3])> {
        let mut toffolis = Vec::new();
        for (depth, layer) in self.dag.multigraph_layers().enumerate() {
            for node in layer {
                let NodeType::Operation(inst) = &self.dag[node] else {
                    continue;
                };
                self.depth[node.index()] = depth;
                if inst.op.try_standard_gate() == Some(StandardGate::CCX) {
                    let &[a, b, target] = self.dag.get_qargs(inst.qubits) else {
                        unreachable!("a CCX gate has three qubits")
                    };
                    // The two controls are interchangeable on a CCX.
                    toffolis.push((node, [a.min(b), a.max(b), target]));
                }
            }
        }
        toffolis
    }

    /// Group CCX gates by their controls and target, and try the nearest candidates first.
    fn find_pairs(
        &mut self,
        toffolis: &[(NodeIndex, [Qubit; 3])],
        rule: Rule,
        max_candidates: usize,
    ) {
        let mut unmatched = HashMap::<[Qubit; 3], VecDeque<NodeIndex>>::new();
        'nodes: for &(second, qubits) in toffolis {
            if self.replacements.contains_key(&second) {
                continue;
            }

            let candidates = unmatched.entry(qubits).or_default();
            for (index, &first) in candidates.iter().enumerate().rev() {
                let Some(replacement) = self.match_pair(first, second, qubits, rule) else {
                    continue;
                };
                let first_replacement = match replacement {
                    Replacement::Rccx(_) => replacement,
                    Replacement::Remove | Replacement::Cx(_) => Replacement::Remove,
                };
                self.replacements.insert(first, first_replacement);
                self.replacements.insert(second, replacement);
                candidates.remove(index);
                continue 'nodes;
            }

            if candidates.len() == max_candidates {
                candidates.pop_front();
            }
            candidates.push_back(second);
        }
    }

    /// Return the replacement for the second CCX if the pair matches the rule.
    fn match_pair(
        &self,
        first: NodeIndex,
        second: NodeIndex,
        qubits: [Qubit; 3],
        rule: Rule,
    ) -> Option<Replacement> {
        let mut gap = Gap {
            pair_qubits: qubits,
            rule,
            tracked: IndexSet::from_iter(qubits),
            actions: Vec::new(),
            pending: BTreeMap::new(),
            remaining_visits: self.max_gap,
        };
        self.enqueue_successors(first, second, Visit::TrackQubits, &mut gap)?;

        // Layer order ensures that all paths to a node are known before we visit it.
        while let Some(((_, node), visit)) = gap.pending.pop_first() {
            gap.remaining_visits -= 1;
            let next_visit = match visit {
                Visit::TrackQubits => self.visit_node(node, &mut gap)?,
                Visit::CheckDependency => Visit::CheckDependency,
            };
            if gap.tracked.len() > self.max_qubits {
                return None;
            }
            self.enqueue_successors(node, second, next_visit, &mut gap)?;
        }
        compare(&gap.actions, gap.tracked.len(), qubits, rule)
    }

    fn enqueue_successors(
        &self,
        node: NodeIndex,
        second: NodeIndex,
        visit: Visit,
        gap: &mut Gap,
    ) -> Option<()> {
        let end_depth = self.depth[second.index()];
        for edge in self.dag.dag().edges_directed(node, Outgoing) {
            let next = edge.target();
            let depth = self.depth[next.index()];
            match visit {
                Visit::TrackQubits => {
                    let Wire::Qubit(q) = edge.weight() else {
                        continue;
                    };
                    if depth < end_depth && gap.tracked.contains(q) {
                        gap.pending
                            .entry((depth, next))
                            .or_insert(Visit::TrackQubits);
                    }
                }
                Visit::CheckDependency => {
                    // An unsupported operation can run after the pair only if no path
                    // leads back to the second CCX, including through classical wires.
                    if next == second {
                        return None;
                    }
                    if depth < end_depth {
                        // A dependency on any wire takes precedence over a normal visit.
                        gap.pending.insert((depth, next), Visit::CheckDependency);
                    }
                }
            }
            if gap.pending.len() > gap.remaining_visits {
                return None;
            }
        }
        Some(())
    }

    /// Record the gate at `node`, or the gate that an earlier match left in its place.
    fn visit_node(&self, node: NodeIndex, gap: &mut Gap) -> Option<Visit> {
        if let Some(replacement) = self.replacements.get(&node) {
            let Some((gate, qargs)) = replacement.gate() else {
                return Some(Visit::TrackQubits);
            };
            // A CX replacement can omit the only control shared with this pair.
            if !qargs.iter().any(|q| gap.tracked.contains(q)) {
                return Some(Visit::TrackQubits);
            }
            return gap.record_gate(Some(gate), qargs);
        }
        let inst = self.dag[node].unwrap_operation();
        gap.record_gate(inst.op.try_standard_gate(), self.dag.get_qargs(inst.qubits))
    }

    fn apply_replacements(&self) -> Result<DAGCircuit, DAGError> {
        self.dag.rebuild_dag_with(
            |out, inst, node| -> Result<(), DAGError> {
                let Some(replacement) = self.replacements.get(&node) else {
                    out.push_back(inst.clone())?;
                    return Ok(());
                };
                if let Some((gate, qargs)) = replacement.gate() {
                    let qubits = out.insert_qargs(qargs);
                    out.push_back(PackedInstruction::from_standard_gate(gate, None, qubits))?;
                }
                Ok(())
            },
            VarsMode::Alike,
            BlocksMode::Keep,
        )
    }
}

impl Gap {
    /// Record the gate's effect and decide which wires to follow.
    fn record_gate(&mut self, gate: Option<StandardGate>, qargs: &[Qubit]) -> Option<Visit> {
        match gate {
            Some(StandardGate::I) => return Some(Visit::TrackQubits),
            Some(StandardGate::X | StandardGate::CX | StandardGate::CCX) => (),
            Some(StandardGate::RCCX) if self.rule == Rule::RelativePhase => (),
            Some(gate) if DIAGONAL_GATES.contains(&gate) => {
                if self.rule == Rule::Permutation {
                    let indices = qargs.iter().filter_map(|q| self.tracked.get_index_of(q));
                    self.actions.extend(indices.map(Action::CheckPhase));
                }
                return Some(Visit::TrackQubits);
            }
            _ if qargs.iter().any(|q| self.pair_qubits.contains(q)) => return None,
            _ => return Some(Visit::CheckDependency),
        }

        // A controlled flip commutes with a diagonal operator on its controls.
        if self.rule == Rule::RelativePhase && !self.tracked.contains(qargs.last()?) {
            return Some(Visit::TrackQubits);
        }
        let indices = qargs
            .iter()
            .map(|&q| self.tracked.insert_full(q).0)
            .collect();
        self.actions.push(Action::Flip(indices));
        Some(Visit::TrackQubits)
    }
}

fn apply_flip(state: &mut [u64], qubits: &[usize]) {
    let (&target, controls) = qubits.split_last().expect("a flip has a target");
    state[target] ^= controls.iter().fold(u64::MAX, |flip, &q| flip & state[q]);
}

/// Return the target bits that differ with and without the CCX pair.
/// A change on another qubit or at a phase check rules out both removal and CX.
fn permutation_difference(
    actions: &[Action],
    state: &mut [u64],
    paired: &mut [u64],
) -> Option<u64> {
    paired.copy_from_slice(state);
    paired[2] ^= paired[0] & paired[1];
    for action in actions {
        match action {
            Action::Flip(qubits) => {
                apply_flip(state, qubits);
                apply_flip(paired, qubits);
            }
            // Equal inputs give equal phases, even for symbolic angles.
            Action::CheckPhase(q) if state[*q] != paired[*q] => return None,
            Action::CheckPhase(_) => (),
        }
    }
    paired[2] ^= paired[0] & paired[1];

    if state[..2] != paired[..2] || state[3..] != paired[3..] {
        return None;
    }
    Some(state[2] ^ paired[2])
}

/// Return the replacement that works for every basis state, checking 64 states at a time.
fn compare(
    actions: &[Action],
    width: usize,
    [a, b, target]: [Qubit; 3],
    rule: Rule,
) -> Option<Replacement> {
    // Each bit represents one input. The first three words are the CCX controls and target.
    const INPUTS: [u64; 6] = [
        0xaaaa_aaaa_aaaa_aaaa,
        0xcccc_cccc_cccc_cccc,
        0xf0f0_f0f0_f0f0_f0f0,
        0xff00_ff00_ff00_ff00,
        0xffff_0000_ffff_0000,
        0xffff_ffff_0000_0000,
    ];
    let num_states = 1usize.checked_shl(width as u32)?;
    let mut state = vec![0; width];
    let mut paired = vec![0; width];
    let mut can_remove = rule == Rule::Permutation;
    let mut valid_controls = [true, true];

    for start in (0..num_states).step_by(u64::BITS as usize) {
        // Qubits above the first six have a constant value within a batch.
        for (i, word) in state.iter_mut().enumerate() {
            *word = match INPUTS.get(i) {
                Some(&input) => input,
                None if start & (1 << i) != 0 => u64::MAX,
                None => 0,
            };
        }

        match rule {
            Rule::Permutation => {
                let difference = permutation_difference(actions, &mut state, &mut paired)?;
                // A CX after the gap flips the target exactly when its control is set.
                can_remove &= difference == 0;
                for i in 0..2 {
                    valid_controls[i] &= difference == state[i];
                }
            }
            Rule::RelativePhase => {
                for action in actions {
                    if let Action::Flip(qubits) = action {
                        apply_flip(&mut state, qubits);
                    }
                }
                // RCCX adds i^(a & b) * (-1)^(a & target) before the flip.
                // The gap must preserve both factors for one order of the controls.
                if state[0] & state[1] != INPUTS[0] & INPUTS[1] {
                    return None;
                }
                for i in 0..2 {
                    valid_controls[i] &= state[i] & state[2] == INPUTS[i] & INPUTS[2];
                }
            }
        }
        if !can_remove && !valid_controls[0] && !valid_controls[1] {
            return None;
        }
    }

    if can_remove {
        return Some(Replacement::Remove);
    }
    let [control, other] = if valid_controls[0] { [a, b] } else { [b, a] };
    Some(match rule {
        Rule::Permutation => Replacement::Cx([control, target]),
        Rule::RelativePhase => Replacement::Rccx([control, other, target]),
    })
}

/// Optimize pairs of Toffoli gates on the same controls and target.
pub fn run_optimize_toffoli_pairs(
    dag: &mut DAGCircuit,
    use_rccx: bool,
    max_gap: usize,
    max_candidates: usize,
    max_qubits: usize,
) -> Result<(), DAGError> {
    if dag.get_op_counts().get("ccx").copied().unwrap_or_default() < 2
        || max_candidates == 0
        || max_qubits < 3
    {
        return Ok(());
    }
    let mut search = Search {
        dag,
        // Output nodes lie beyond every operation, including on wires that end early.
        depth: vec![usize::MAX; dag.dag().node_bound()],
        replacements: HashMap::new(),
        max_gap,
        max_qubits,
    };
    let toffolis = search.collect_toffolis();

    // A relative-phase replacement can prevent a later cancellation.
    search.find_pairs(&toffolis, Rule::Permutation, max_candidates);
    if use_rccx {
        search.find_pairs(&toffolis, Rule::RelativePhase, max_candidates);
    }

    if !search.replacements.is_empty() {
        *dag = search.apply_replacements()?;
    }
    Ok(())
}

#[pyfunction(name = "optimize_toffoli_pairs")]
pub fn py_run_optimize_toffoli_pairs(
    dag: &mut PyDAGCircuit,
    use_rccx: bool,
    max_gap: usize,
    max_candidates: usize,
    max_qubits: usize,
) -> PyResult<()> {
    Ok(run_optimize_toffoli_pairs(
        dag.try_write()?,
        use_rccx,
        max_gap,
        max_candidates,
        max_qubits,
    )?)
}

#[pymodule(
    submodule,
    module = "qiskit._accelerate",
    name = "optimize_toffoli_pairs"
)]
pub mod optimize_toffoli_pairs_mod {
    #[pymodule_export]
    use super::py_run_optimize_toffoli_pairs;
}

#[cfg(test)]
mod tests {
    use super::{Action, Replacement, Rule, compare};
    use qiskit_circuit::Qubit;
    use smallvec::smallvec;

    const PAIR: [Qubit; 3] = [Qubit(0), Qubit(1), Qubit(2)];

    #[test]
    fn test_permutation_must_match_across_batches() {
        // The first 64 inputs permit removal. The next 64 require a CX from qubit 1.
        let actions = [Action::Flip(smallvec![6, 0])];
        assert!(compare(&actions, 7, PAIR, Rule::Permutation).is_none());
    }

    #[test]
    fn test_second_batch_restricts_rccx_control_order() {
        // The target flips only when qubit 6 is one and qubit 1 is zero.
        // Only qubit 1 can be the first RCCX control in both batches.
        let actions = [
            Action::Flip(smallvec![1]),
            Action::Flip(smallvec![6, 1, 2]),
            Action::Flip(smallvec![1]),
        ];
        assert!(matches!(
            compare(&actions, 7, PAIR, Rule::RelativePhase),
            Some(Replacement::Rccx([Qubit(1), Qubit(0), Qubit(2)]))
        ));
    }
}
