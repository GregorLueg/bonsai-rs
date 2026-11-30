//! Test fixtures shared by the search modules.

use crate::errors::BonsaiErrors;
use crate::model::global::{UpState, optimise_branch_lengths};
use crate::model::likelihood::NodeState;
use crate::search::Leaves;
use crate::search::polytomy::{CentreStar, build_centre_star};
use crate::tree::Tree;
use crate::tree::simulate::{SimulatedData, SimulationParams, simulate_binary};
use crate::utils::traits::BonsaiFloat;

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

/// Build the star around a node from fully settled rows: its children, plus
/// its upstream side. The eager reference for the lazy builders.
///
/// The upstream member is [`UpState`]'s row for the centre, with the centre's
/// own branch, so nothing is transformed on the way in.
///
/// ### Params
///
/// * `tree` - The tree
/// * `down` - Down rows, settled by [`NodeState::prune`] against this tree
/// * `up` - Up rows, settled by [`UpState::sweep`] against the same
/// * `centre` - Internal node to build the star around
///
/// ### Returns
///
/// The star, or `NodeOutOfRange` for an index outside the arena, or
/// `MalformedTree` if the centre is a leaf.
pub(crate) fn centre_star<T: BonsaiFloat>(
    tree: &Tree,
    down: &NodeState<T>,
    up: &UpState<T>,
    centre: u32,
) -> Result<CentreStar<T>, BonsaiErrors> {
    build_centre_star(
        tree,
        down.n_features(),
        centre,
        |child, m, w| {
            m.extend_from_slice(down.means(child));
            w.extend_from_slice(down.precisions(child));
        },
        |m, w| {
            m.extend_from_slice(up.means(centre));
            w.extend_from_slice(up.precisions(centre));
        },
    )
}
