//! Test fixtures shared by the search modules.

use crate::model::global::optimise_branch_lengths;
use crate::model::likelihood::NodeState;
use crate::search::Leaves;
use crate::tree::Tree;
use crate::tree::simulate::{SimulatedData, SimulationParams, simulate_binary};

/// A small simulated dataset on a balanced tree.
///
/// ### Params
///
/// * `n_leaves` - Number of leaves, a power of two
/// * `n_features` - Number of features
/// * `seed` - Simulation seed
///
/// ### Returns
///
/// The data and its precisions.
pub(crate) fn dataset(
    n_leaves: usize,
    n_features: usize,
    seed: u64,
) -> (SimulatedData<f64>, Vec<f64>) {
    let data = simulate_binary::<f64>(Some(SimulationParams {
        n_leaves,
        n_features,
        seed,
        ..SimulationParams::default()
    }))
    .expect("simulate");
    let precisions = data.precisions();
    (data, precisions)
}

/// A tree with its branch lengths optimised, as search step 4 leaves them.
///
/// ### Params
///
/// * `tree` - Starting topology
/// * `leaves` - The leaf data
///
/// ### Returns
///
/// The tree with its branch lengths optimised.
pub(crate) fn optimised(tree: &Tree, leaves: Leaves<'_, f64>) -> Tree {
    let mut tree = tree.clone();
    let mut state = NodeState::new(
        tree.n_nodes(),
        leaves.n_features,
        leaves.means,
        leaves.precisions,
    )
    .expect("state");
    optimise_branch_lengths(&mut tree, &mut state, None).expect("branch lengths");
    tree
}

/// Leaves below every node of a tree.
///
/// ### Params
///
/// * `tree` - The tree
///
/// ### Returns
///
/// One sorted leaf set per node.
pub(crate) fn leaf_sets(tree: &Tree) -> Vec<Vec<u32>> {
    let mut sets: Vec<Vec<u32>> = vec![Vec::new(); tree.n_nodes()];
    for leaf in 0..tree.n_leaves() {
        sets[leaf].push(leaf as u32);
    }
    for node in tree.internal_postorder() {
        let mut here: Vec<u32> = tree
            .children(node)
            .iter()
            .flat_map(|&c| sets[c as usize].clone())
            .collect();
        here.sort_unstable();
        sets[node as usize] = here;
    }
    sets
}
