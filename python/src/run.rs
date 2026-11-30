//! The reconstruction entry points: Sanity, the S5 conversion, Bonsai, the
//! chain from counts and the simulator.
//!
//! Every numeric entry point dispatches on the input's element type, so
//! `float32` in means `float32` storage throughout.

// Aliased: this file's `bonsai` and `from_sanity` are the Python entry points.
use bonsai_rs::bonsai::bonsai as bonsai_run;
use bonsai_rs::ingest::from_sanity as s5;
use bonsai_rs::prelude::*;
use bonsai_rs::tree::simulate::{
    SimulationParams, simulate_binary, simulate_binary_random_branches, simulate_unbalanced,
};
use numpy::{Element, IntoPyArray, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use sanity_sc_rs::SanityOutput;
use sanity_sc_rs::config::{SanityParams, VarianceRule, Verbosity as SanityVerbosity};
use sanity_sc_rs::float::SanityFloat;
use sanity_sc_rs::input::CountMatrix;

use crate::convert::{flat, result_out, slice, tree_out};
use crate::error::BErr;
use crate::gpu::{check, run_sanity};

/// What a float has to be to go through every path in this file.
pub(crate) trait Float: BonsaiFloat + SanityFloat + Element {}
impl<T: BonsaiFloat + SanityFloat + Element> Float for T {}

/// A reconstruction from counts: the result, its features and the genes S5
/// dropped, both as rows of the count matrix.
pub(crate) type Fitted<T> = (BonsaiResult<T>, Vec<usize>, Vec<usize>);

/////////////
// Helpers //
/////////////

/// Two same-typed matrices, borrowed from numpy.
enum Pair<'py> {
    /// Both `float32`.
    F32(PyReadonlyArray2<'py, f32>, PyReadonlyArray2<'py, f32>),
    /// Both `float64`.
    F64(PyReadonlyArray2<'py, f64>, PyReadonlyArray2<'py, f64>),
}

/// Borrow two arrays that must share a float type.
///
/// ### Params
///
/// * `a`, `b` - The arrays
///
/// ### Returns
///
/// Both, typed, or a `TypeError` if they are not both `float32` or both
/// `float64`. The Python layer has already cast, so this is a backstop.
fn pair<'py>(a: &Bound<'py, PyAny>, b: &Bound<'py, PyAny>) -> PyResult<Pair<'py>> {
    if let (Ok(x), Ok(y)) = (a.extract(), b.extract()) {
        return Ok(Pair::F32(x, y));
    }
    if let (Ok(x), Ok(y)) = (a.extract(), b.extract()) {
        return Ok(Pair::F64(x, y));
    }
    Err(PyTypeError::new_err(
        "means and sds must both be float32 or both float64",
    ))
}

/// Resolve the exposed knobs into a full parameter set.
///
/// ### Params
///
/// * `start` - `"linkage"` or `"greedy"`
/// * `search` - `"approximate"` or `"exact"`, for SPR and NNI together
/// * `min_snr` - Signal-to-noise floor, `None` for the default
/// * `max_amp` - S5 amplification cap, `None` for the default
/// * `reroot` - Reroot for display once the search is done
///
/// ### Returns
///
/// The parameters, or a `ValueError` on an unknown start or search.
pub(crate) fn params(
    start: &str,
    search: &str,
    min_snr: Option<f64>,
    max_amp: Option<f64>,
    reroot: bool,
) -> PyResult<BonsaiParams> {
    let d = BonsaiParams::default();
    let start = match start {
        "linkage" => StartTree::Linkage,
        "greedy" => StartTree::GreedyMerge,
        s => return Err(PyValueError::new_err(format!("unknown start '{s}'"))),
    };
    let (spr, nni) = match search {
        "approximate" => (d.spr, d.nni),
        "exact" => (
            SprParams {
                search: SprSearch::Exact,
                ..d.spr
            },
            NniParams {
                search: NniSearch::Exact,
                ..d.nni
            },
        ),
        s => return Err(PyValueError::new_err(format!("unknown search '{s}'"))),
    };
    Ok(BonsaiParams {
        start,
        spr,
        nni,
        ingest: IngestParams {
            min_signal_to_noise: min_snr.unwrap_or(d.ingest.min_signal_to_noise),
            max_sanity_amplification: max_amp.unwrap_or(d.ingest.max_sanity_amplification),
        },
        reroot,
        ..d
    })
}

/// Build a Sanity parameter set from the rule name.
///
/// ### Params
///
/// * `rule` - `"marginalise"`, `"posterior_mean"`, `"max_posterior"` or
///   `"fixed"`
/// * `fixed_variance` - The variance for `"fixed"`, ignored otherwise
/// * `verbose` - `0` quiet, `1` a header and progress over genes, `2` adds
///   the per-batch stage split on the GPU
///
/// ### Returns
///
/// The parameters, or a `ValueError`.
pub(crate) fn sanity_params(
    rule: &str,
    fixed_variance: Option<f64>,
    verbose: usize,
) -> PyResult<SanityParams> {
    let variance_rule = match (rule, fixed_variance) {
        ("marginalise", _) => VarianceRule::Marginalise,
        ("posterior_mean", _) => VarianceRule::PosteriorMean,
        ("max_posterior", _) => VarianceRule::MaxPosterior,
        ("fixed", Some(v)) => VarianceRule::Fixed(v),
        ("fixed", None) => {
            return Err(PyValueError::new_err(
                "variance_rule 'fixed' needs fixed_variance",
            ));
        }
        (r, _) => {
            return Err(PyValueError::new_err(format!(
                "unknown variance_rule '{r}'"
            )));
        }
    };
    Ok(SanityParams {
        variance_rule,
        verbosity: match verbose {
            0 => SanityVerbosity::Quiet,
            1 => SanityVerbosity::Normal,
            _ => SanityVerbosity::Detailed,
        },
        ..SanityParams::default()
    })
}

/// Assemble the gene-major count matrix Sanity reads.
///
/// ### Params
///
/// * `indices` - Cell index of each stored count, gene by gene
/// * `values` - The counts
/// * `indptr` - Gene offsets into `indices`, `n_genes + 1` long
/// * `n_cells` - Number of cells
///
/// ### Returns
///
/// The matrix, or a `ValueError` naming the structural fault.
fn counts_in(
    indices: &PyReadonlyArray1<'_, u32>,
    values: &PyReadonlyArray1<'_, u32>,
    indptr: &PyReadonlyArray1<'_, i64>,
    n_cells: usize,
) -> PyResult<CountMatrix> {
    let indptr: Vec<usize> = slice(indptr)?.iter().map(|&x| x as usize).collect();
    Ok(CountMatrix::new(
        slice(indices)?.to_vec(),
        slice(values)?.to_vec(),
        indptr,
        n_cells,
    )
    .map_err(BErr::from)?)
}

////////////
// Sanity //
////////////

/// Run Sanity over gene-major sparse counts.
///
/// ### Params
///
/// * `indices`, `values`, `indptr`, `n_cells` - The counts, as [`counts_in`]
/// * `cell_totals` - Total UMIs per cell over all genes
/// * `rule`, `fixed_variance` - As [`sanity_params`]
/// * `double` - `float64` storage instead of `float32`
/// * `gpu` - Run Sanity on the GPU, see [`crate::gpu`]
/// * `verbose` - As [`sanity_params`]
///
/// ### Returns
///
/// A dict of gene-major `(n_genes, n_cells)` matrices and per-gene vectors.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn sanity<'py>(
    py: Python<'py>,
    indices: PyReadonlyArray1<'py, u32>,
    values: PyReadonlyArray1<'py, u32>,
    indptr: PyReadonlyArray1<'py, i64>,
    n_cells: usize,
    cell_totals: PyReadonlyArray1<'py, f64>,
    rule: &str,
    fixed_variance: Option<f64>,
    double: bool,
    gpu: bool,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    check(gpu)?;
    let counts = counts_in(&indices, &values, &indptr, n_cells)?;
    let totals = slice(&cell_totals)?;
    let sp = sanity_params(rule, fixed_variance, verbose)?;
    if double {
        sanity_out::<f64>(py, &counts, totals, sp, gpu)
    } else {
        sanity_out::<f32>(py, &counts, totals, sp, gpu)
    }
}

/// [`sanity`] at one float type.
///
/// ### Params
///
/// * `py` - Attached interpreter token
/// * `counts` - The counts
/// * `totals` - Total UMIs per cell
/// * `sp` - Sanity parameters
/// * `gpu` - Run Sanity on the GPU
///
/// ### Returns
///
/// As [`sanity`].
fn sanity_out<'py, T: Float>(
    py: Python<'py>,
    counts: &CountMatrix,
    totals: &[f64],
    sp: SanityParams,
    gpu: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let out = py.detach(|| run_sanity::<T>(counts, totals, sp, gpu))?;
    sanity_dict(py, out)
}

/// Pack a Sanity run into a dict of numpy arrays.
///
/// ### Params
///
/// * `py` - Attached interpreter token
/// * `out` - The run
///
/// ### Returns
///
/// Gene-major `(n_genes, n_cells)` matrices and per-gene vectors, over the
/// genes the run stored.
pub(crate) fn sanity_dict<'py, T: Float>(
    py: Python<'py>,
    out: SanityOutput<T>,
) -> PyResult<Bound<'py, PyDict>> {
    let (g, c) = (out.n_genes, out.n_cells);
    let d = PyDict::new(py);
    d.set_item(
        "log_fold_changes",
        out.log_fold_changes.into_pyarray(py).reshape([g, c])?,
    )?;
    d.set_item(
        "error_bars",
        out.error_bars.into_pyarray(py).reshape([g, c])?,
    )?;
    d.set_item("mean_log_quotient", out.mean_log_quotient.into_pyarray(py))?;
    d.set_item(
        "mean_log_quotient_error",
        out.mean_log_quotient_error.into_pyarray(py),
    )?;
    d.set_item("variance", out.variance.into_pyarray(py))?;
    Ok(d)
}

/// Recover likelihood means and SDs from Sanity posteriors (S5).
///
/// ### Params
///
/// * `posterior_means` - Log fold changes, `(n_cells, n_genes)`
/// * `posterior_sds` - Their error bars, same shape and type
/// * `variances` - Sanity's per-gene variance
/// * `max_amp` - Amplification cap, `None` for the default
///
/// ### Returns
///
/// A dict with `means`, `sds`, `variances`, `features` and `dropped`.
#[pyfunction]
pub fn from_sanity<'py>(
    py: Python<'py>,
    posterior_means: &Bound<'py, PyAny>,
    posterior_sds: &Bound<'py, PyAny>,
    variances: PyReadonlyArray1<'py, f64>,
    max_amp: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let v = slice(&variances)?;
    match pair(posterior_means, posterior_sds)? {
        Pair::F32(m, s) => s5_out(py, &m, &s, v, max_amp),
        Pair::F64(m, s) => s5_out(py, &m, &s, v, max_amp),
    }
}

/// [`from_sanity`] at one float type.
///
/// ### Params
///
/// As [`from_sanity`], typed.
///
/// ### Returns
///
/// As [`from_sanity`].
fn s5_out<'py, T: Float>(
    py: Python<'py>,
    m: &PyReadonlyArray2<'py, T>,
    s: &PyReadonlyArray2<'py, T>,
    v: &[f64],
    max_amp: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let (mean, n, p) = flat(m)?;
    let (sd, _, _) = flat(s)?;
    let ip = params("linkage", "approximate", None, max_amp, true)?.ingest;
    let lik = py
        .detach(|| s5(mean, sd, n, p, v, Some(ip)))
        .map_err(BErr)?;
    let k = lik.features.len();
    let d = PyDict::new(py);
    d.set_item("means", lik.means.into_pyarray(py).reshape([n, k])?)?;
    d.set_item("sds", lik.sds.into_pyarray(py).reshape([n, k])?)?;
    d.set_item("variances", lik.variances.into_pyarray(py))?;
    d.set_item(
        "features",
        lik.features
            .iter()
            .map(|&x| x as i64)
            .collect::<Vec<_>>()
            .into_pyarray(py),
    )?;
    d.set_item(
        "dropped",
        lik.dropped
            .iter()
            .map(|&x| x as i64)
            .collect::<Vec<_>>()
            .into_pyarray(py),
    )?;
    Ok(d)
}

////////////
// Bonsai //
////////////

/// Reconstruct a tree from means and standard deviations.
///
/// ### Params
///
/// * `means`, `sds` - `(n_cells, n_features)`, both `float32` or both `float64`
/// * `variances` - Per-feature variance, `None` to estimate
/// * `start`, `search`, `min_snr`, `reroot` - As [`params`]
/// * `verbose` - `0` quiet, `1` one line per step, `2` progress within steps
///
/// ### Returns
///
/// The dict `convert::result_out` builds.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn bonsai<'py>(
    py: Python<'py>,
    means: &Bound<'py, PyAny>,
    sds: &Bound<'py, PyAny>,
    variances: Option<PyReadonlyArray1<'py, f64>>,
    start: &str,
    search: &str,
    min_snr: Option<f64>,
    reroot: bool,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let v = variances.as_ref().map(slice).transpose()?;
    let bp = params(start, search, min_snr, None, reroot)?;
    let verbosity = parse_verbosity_level(verbose);
    match pair(means, sds)? {
        Pair::F32(m, s) => bonsai_out(py, &m, &s, v, bp, verbosity),
        Pair::F64(m, s) => bonsai_out(py, &m, &s, v, bp, verbosity),
    }
}

/// [`bonsai`] at one float type.
///
/// ### Params
///
/// As [`bonsai`], typed and resolved.
///
/// ### Returns
///
/// As [`bonsai`].
fn bonsai_out<'py, T: Float>(
    py: Python<'py>,
    m: &PyReadonlyArray2<'py, T>,
    s: &PyReadonlyArray2<'py, T>,
    v: Option<&[f64]>,
    bp: BonsaiParams,
    verbosity: Verbosity,
) -> PyResult<Bound<'py, PyDict>> {
    let (mean, n, p) = flat(m)?;
    let (sd, _, _) = flat(s)?;
    let res = py
        .detach(|| bonsai_run(mean, sd, n, p, v, Some(bp), verbosity))
        .map_err(BErr)?;
    let features = res.features.clone();
    result_out(py, res, features, Vec::new())
}

/// Counts to tree: Sanity, S5, then Bonsai, without leaving Rust.
///
/// ### Params
///
/// * `indices`, `values`, `indptr`, `n_cells` - The counts, as [`counts_in`]
/// * `cell_totals` - Total UMIs per cell over all genes
/// * `rule`, `fixed_variance` - As [`sanity_params`]
/// * `double` - `float64` storage instead of `float32`
/// * `gpu` - Run Sanity on the GPU, see [`crate::gpu`]
/// * `start`, `search`, `min_snr`, `max_amp`, `reroot` - As [`params`]
/// * `verbose` - As [`bonsai`] for the tree search, and passed to Sanity
///
/// ### Returns
///
/// The dict `convert::result_out` builds, with `features` and `dropped`
/// indexing the genes of the count matrix.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn bonsai_from_counts<'py>(
    py: Python<'py>,
    indices: PyReadonlyArray1<'py, u32>,
    values: PyReadonlyArray1<'py, u32>,
    indptr: PyReadonlyArray1<'py, i64>,
    n_cells: usize,
    cell_totals: PyReadonlyArray1<'py, f64>,
    rule: &str,
    fixed_variance: Option<f64>,
    double: bool,
    gpu: bool,
    start: &str,
    search: &str,
    min_snr: Option<f64>,
    max_amp: Option<f64>,
    reroot: bool,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    check(gpu)?;
    let counts = counts_in(&indices, &values, &indptr, n_cells)?;
    let totals = slice(&cell_totals)?;
    let sp = sanity_params(rule, fixed_variance, verbose)?;
    let bp = params(start, search, min_snr, max_amp, reroot)?;
    let verbosity = parse_verbosity_level(verbose);
    if double {
        chain::<f64>(py, &counts, totals, sp, bp, gpu, verbosity)
    } else {
        chain::<f32>(py, &counts, totals, sp, bp, gpu, verbosity)
    }
}

/// [`bonsai_from_counts`] at one float type.
///
/// ### Params
///
/// * `py` - Attached interpreter token
/// * `counts` - The counts
/// * `totals` - Total UMIs per cell
/// * `sp`, `bp` - Sanity and Bonsai parameters
/// * `gpu` - Run Sanity on the GPU
/// * `verbosity` - How much the tree search prints
///
/// ### Returns
///
/// As [`bonsai_from_counts`].
fn chain<'py, T: Float>(
    py: Python<'py>,
    counts: &CountMatrix,
    totals: &[f64],
    sp: SanityParams,
    bp: BonsaiParams,
    gpu: bool,
    verbosity: Verbosity,
) -> PyResult<Bound<'py, PyDict>> {
    let (res, features, dropped) = py.detach(|| -> Result<_, BErr> {
        let out = run_sanity::<T>(counts, totals, sp, gpu)?;
        tree_from_sanity(&out, bp, verbosity)
    })?;
    result_out(py, res, features, dropped)
}

/// S5 then Bonsai over a finished Sanity run.
///
/// ### Params
///
/// * `out` - The Sanity run, full or from a `sanity_select`
/// * `bp` - Bonsai parameters, whose ingest knobs drive S5
/// * `verbosity` - How much the tree search prints
///
/// ### Returns
///
/// The reconstruction, the retained features and the genes S5 dropped, both
/// as row indices of the count matrix Sanity was given.
pub(crate) fn tree_from_sanity<T: Float>(
    out: &SanityOutput<T>,
    bp: BonsaiParams,
    verbosity: Verbosity,
) -> Result<Fitted<T>, BErr> {
    let lik = from_sanity_output(out, Some(bp.ingest))?;
    let res = bonsai_run(
        &lik.means,
        &lik.sds,
        lik.n_cells,
        lik.features.len(),
        Some(&lik.variances),
        Some(bp),
        verbosity,
    )?;
    // `res.features` indexes the S5 survivors; map back to the count matrix.
    let features = res.features.iter().map(|&k| lik.features[k]).collect();
    Ok((res, features, lik.dropped))
}

//////////////
// Simulate //
//////////////

/// Data drawn by Brownian motion on a known tree (SPEC 13.1).
///
/// ### Params
///
/// * `kind` - `"binary"`, `"random_branches"` or `"unbalanced"`
/// * `n_leaves` - Cells; a power of two for the balanced kinds
/// * `n_features` - Features
/// * `branch_length` - Branch length, ignored by `"random_branches"`
/// * `noise_sd` - Error-bar scale relative to the data spread
/// * `noise_spread` - Log-uniform spread of the error bars about `noise_sd`
/// * `seed` - Seed
///
/// ### Returns
///
/// A dict with the tree, `truth`, `means`, `sds` and `variances`. Everything
/// but `variances` is in transformed units.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn simulate<'py>(
    py: Python<'py>,
    kind: &str,
    n_leaves: usize,
    n_features: usize,
    branch_length: f64,
    noise_sd: f64,
    noise_spread: f64,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let sp = Some(SimulationParams {
        n_leaves,
        n_features,
        branch_length,
        noise_sd,
        noise_spread,
        seed,
        ..SimulationParams::default()
    });
    let sim = match kind {
        "binary" => simulate_binary::<f64>(sp),
        "random_branches" => simulate_binary_random_branches::<f64>(sp),
        "unbalanced" => simulate_unbalanced::<f64>(sp),
        k => return Err(PyValueError::new_err(format!("unknown simulation '{k}'"))),
    }
    .map_err(BErr)?;
    let (n, p) = (sim.n_leaves, sim.n_features);
    let d = PyDict::new(py);
    tree_out(&d, &sim.tree)?;
    d.set_item("truth", sim.truth.into_pyarray(py).reshape([n, p])?)?;
    d.set_item("means", sim.means.into_pyarray(py).reshape([n, p])?)?;
    d.set_item("sds", sim.sds.into_pyarray(py).reshape([n, p])?)?;
    d.set_item("variances", sim.variances.into_pyarray(py))?;
    Ok(d)
}
