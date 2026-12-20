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

struct Search<'a> {
    dag: &'a DAGCircuit,
    depth: Vec<usize>,
    replacements: HashMap<NodeIndex, Replacement>,
    max_gap: usize,
    max_qubits: usize,
}

impl Search<'_> {
    fn find_pairs(
        &mut self,
        toffolis: &[(NodeIndex, [Qubit; 3])],
        rule: Rule,
        max_candidates: usize,
    ) {
        let mut unmatched = HashMap::<[Qubit; 3], VecDeque<NodeIndex>>::new();
        'nodes: for &(node, qubits) in toffolis {
            if self.replacements.contains_key(&node) {
                continue;
            }
            let candidates = unmatched.entry(qubits).or_default();
            for index in (0..candidates.len()).rev() {
                let first = candidates[index];
                if let Some(replacement) = self.match_pair(first, node, qubits, rule) {
                    let left = match replacement {
                        Replacement::Rccx(_) => replacement,
                        _ => Replacement::Remove,
                    };
                    self.replacements.insert(first, left);
                    self.replacements.insert(node, replacement);
                    candidates.remove(index);
                    continue 'nodes;
                }
            }
            if candidates.len() == max_candidates {
                candidates.pop_front();
            }
            candidates.push_back(node);
        }
    }

    /// Follow the wires on which the permutation or phase can depend.
    /// Gates in the same layer are disjoint.
    fn match_pair(
        &self,
        first: NodeIndex,
        second: NodeIndex,
        qubits: [Qubit; 3],
        rule: Rule,
    ) -> Option<Replacement> {
        let mut tracked = IndexSet::from_iter(qubits);
        let mut actions = Vec::new();
        let mut pending = BTreeMap::new();
        let mut node = first;
        let mut postponed = false;
        let mut remaining = self.max_gap;
        loop {
            for edge in self.dag.dag().edges_directed(node, Outgoing) {
                let next = edge.target();
                // An unsupported operation can run after the pair only if none
                // of its successors reach the second CCX, even on classical wires.
                if postponed && next == second {
                    return None;
                }
                let depth = self.depth[next.index()];
                if depth < self.depth[second.index()]
                    && (postponed || matches!(edge.weight(), Wire::Qubit(q) if tracked.contains(q)))
                {
                    *pending.entry((depth, next)).or_default() |= postponed;
                    if pending.len() > remaining {
                        return None;
                    }
                }
            }
            let Some(((_, next), defer)) = pending.pop_first() else {
                break;
            };
            node = next;
            remaining -= 1;
            postponed = defer;
            if postponed {
                continue;
            }
            let (gate, qargs) = match self.replacements.get(&node) {
                Some(replacement) => {
                    let Some((gate, qargs)) = replacement.gate() else {
                        continue;
                    };
                    // A CX replacement omits one of the original controls.
                    if !qargs.iter().any(|q| tracked.contains(q)) {
                        continue;
                    }
                    (Some(gate), qargs)
                }
                None => {
                    let inst = self.dag[node].unwrap_operation();
                    (inst.op.try_standard_gate(), self.dag.get_qargs(inst.qubits))
                }
            };
            match gate {
                Some(StandardGate::I) => continue,
                Some(StandardGate::X | StandardGate::CX | StandardGate::CCX) => (),
                Some(StandardGate::RCCX) if rule == Rule::RelativePhase => (),
                Some(gate) if DIAGONAL_GATES.contains(&gate) => {
                    if rule == Rule::Permutation {
                        actions.extend(
                            qargs
                                .iter()
                                .filter_map(|q| tracked.get_index_of(q))
                                .map(Action::CheckPhase),
                        );
                    }
                    continue;
                }
                _ if qargs.iter().any(|q| qubits.contains(q)) => return None,
                _ => {
                    postponed = true;
                    continue;
                }
            }
            // A controlled flip commutes with a diagonal operator on its controls.
            if rule == Rule::RelativePhase && !tracked.contains(qargs.last()?) {
                continue;
            }
            actions.push(Action::Flip(
                qargs.iter().map(|&q| tracked.insert_full(q).0).collect(),
            ));
            if tracked.len() > self.max_qubits {
                return None;
            }
        }
        compare(&actions, tracked.len(), qubits, rule)
    }
}

enum Action {
    Flip(SmallVec<[usize; 3]>),
    CheckPhase(usize),
}

fn apply_flip(state: &mut [u64], qubits: &[usize]) {
    let (&target, controls) = qubits.split_last().expect("a flip has a target");
    state[target] ^= controls.iter().fold(u64::MAX, |flip, &q| flip & state[q]);
}

/// Compare 64 basis states at a time. Each bit of a word gives the value
/// of one qubit for a different input. The first three words are the
/// controls and target of the CCX gates.
fn compare(
    actions: &[Action],
    width: usize,
    [a, b, t]: [Qubit; 3],
    rule: Rule,
) -> Option<Replacement> {
    const INPUTS: [u64; 6] = [
        0xaaaa_aaaa_aaaa_aaaa,
        0xcccc_cccc_cccc_cccc,
        0xf0f0_f0f0_f0f0_f0f0,
        0xff00_ff00_ff00_ff00,
        0xffff_0000_ffff_0000,
        0xffff_ffff_0000_0000,
    ];
    let states = 1usize.checked_shl(width as u32)?;
    let mut state = vec![0; width];
    let mut paired = state.clone();
    let mut remove = rule == Rule::Permutation;
    let mut controls = [true, true];
    for start in (0..states).step_by(u64::BITS as usize) {
        for (i, word) in state.iter_mut().enumerate() {
            *word = match INPUTS.get(i) {
                Some(&input) => input,
                None if start & (1 << i) != 0 => u64::MAX,
                None => 0,
            };
        }
        if rule == Rule::Permutation {
            paired.copy_from_slice(&state);
            paired[2] ^= paired[0] & paired[1];
        }
        for action in actions {
            match action {
                Action::Flip(gate) => {
                    apply_flip(&mut state, gate);
                    if rule == Rule::Permutation {
                        apply_flip(&mut paired, gate);
                    }
                }
                // Equal inputs give equal phases, even for symbolic angles.
                Action::CheckPhase(q) if state[*q] != paired[*q] => return None,
                Action::CheckPhase(_) => (),
            }
        }
        if rule == Rule::RelativePhase {
            // Before the CCX permutation, RCCX adds i^(a & b) * (-1)^(a & t).
            // Both factors must be unchanged, for either order of the controls.
            if state[0] & state[1] != INPUTS[0] & INPUTS[1] {
                return None;
            }
            for i in 0..2 {
                controls[i] &= state[i] & state[2] == INPUTS[i] & INPUTS[2];
            }
        } else {
            paired[2] ^= paired[0] & paired[1];
            let difference = state[2] ^ paired[2];
            paired[2] = state[2];
            if state != paired {
                return None;
            }
            remove &= difference == 0;
            for i in 0..2 {
                controls[i] &= difference == state[i];
            }
        }
        if !remove && !controls[0] && !controls[1] {
            return None;
        }
    }
    if remove {
        return Some(Replacement::Remove);
    }
    let [control, other] = if controls[0] { [a, b] } else { [b, a] };
    Some(match rule {
        Rule::RelativePhase => Replacement::Rccx([control, other, t]),
        Rule::Permutation => Replacement::Cx([control, t]),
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
    let mut toffolis = Vec::new();
    for (depth, layer) in dag.multigraph_layers().enumerate() {
        for node in layer {
            let NodeType::Operation(inst) = &dag[node] else {
                continue;
            };
            search.depth[node.index()] = depth;
            if inst.op.try_standard_gate() == Some(StandardGate::CCX) {
                let &[a, b, target] = dag.get_qargs(inst.qubits) else {
                    unreachable!("a CCX gate has three qubits")
                };
                toffolis.push((node, [a.min(b), a.max(b), target]));
            }
        }
    }
    // A relative-phase replacement can prevent a later cancellation.
    search.find_pairs(&toffolis, Rule::Permutation, max_candidates);
    if use_rccx {
        search.find_pairs(&toffolis, Rule::RelativePhase, max_candidates);
    }

    if !search.replacements.is_empty() {
        *dag = dag.rebuild_dag_with(
            |out, inst, node| -> Result<(), DAGError> {
                let instruction = match search.replacements.get(&node) {
                    None => inst.clone(),
                    Some(replacement) => {
                        let Some((gate, qargs)) = replacement.gate() else {
                            return Ok(());
                        };
                        let qubits = out.insert_qargs(qargs);
                        PackedInstruction::from_standard_gate(gate, None, qubits)
                    }
                };
                out.push_back(instruction)?;
                Ok(())
            },
            VarsMode::Alike,
            BlocksMode::Keep,
        )?;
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
