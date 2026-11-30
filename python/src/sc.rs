//! Counts to tree from a cell-major CSR, the layout AnnData hands over.
//!
//! The CSR is borrowed from scipy, never copied on the Python side. One
//! transpose builds the gene-major [`CountMatrix`] Sanity reads, over the
//! candidate genes only. Sanity then stores only the genes that would survive
//! Bonsai's ingest at the storage type ([`sanity_gene_passes_as`]), so the dense posteriors are
//! `n_kept * n_cells`, not `n_genes * n_cells`. From there it is the tail of
//! `bonsai_from_counts`.

use bonsai_rs::prelude::*;
use numpy::{Element, IntoPyArray, PyReadonlyArray1};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use sanity_sc_rs::config::SanityParams;
use sanity_sc_rs::input::CountMatrix;
use sanity_sc_rs::{GeneView, SanityOutput};

use crate::convert::{result_out, slice};
use crate::error::BErr;
use crate::gpu::{check, run_sanity_select};
use crate::run::{Float, params, sanity_dict, sanity_params, tree_from_sanity};

////////////
// Consts //
////////////

/// Marks a gene outside the candidate set in the gene to row map.
const NO_SLOT: u32 = u32::MAX;

///////////
// Types //
///////////

/// A cell-major CSR over `(n_cells, n_genes)`, borrowed from scipy.
struct CellMajor<'a, T, I> {
    /// Stored values, one per non-zero.
    data: &'a [T],
    /// Gene of each stored value.
    indices: &'a [I],
    /// Row offsets, `n_cells + 1`, already checked and widened.
    indptr: Vec<usize>,
    /// Number of genes.
    n_genes: usize,
}

/////////////
// Helpers //
/////////////

/// A CSR value dtype the counts can be read in without a copy.
trait Count: Copy + Element + Sync {
    /// The value as `f64`, exact for every count Sanity accepts.
    ///
    /// ### Returns
    ///
    /// The value, rounded only past `2^53`, which the `u32` check rejects.
    fn to_f64(self) -> f64;
}

/// [`Count`] for the dtypes AnnData stores counts in.
macro_rules! impl_count {
    ($($t:ty),*) => {$(
        impl Count for $t {
            #[inline]
            fn to_f64(self) -> f64 {
                self as f64
            }
        }
    )*};
}
impl_count!(f32, f64, i32, i64, u16, u32);

/// A scipy index as `usize`.
///
/// ### Params
///
/// * `i` - The index, `int32` or `int64`
///
/// ### Returns
///
/// The index, or a `ValueError` if it is negative.
#[inline]
fn to_index<I: Copy + TryInto<usize>>(i: I) -> PyResult<usize> {
    i.try_into()
        .map_err(|_| PyValueError::new_err("the sparse matrix holds a negative index"))
}

/// Check the CSR buffers agree and widen `indptr`.
///
/// ### Params
///
/// * `data` - Stored values
/// * `indices` - Gene of each stored value
/// * `indptr` - Row offsets
/// * `n_genes` - Number of columns
///
/// ### Returns
///
/// The borrowed matrix, or a `ValueError` if the offsets are not monotone,
/// disagree with the buffer lengths, or there are more cells than `u32` holds.
fn cell_major<'a, T, I: Copy + TryInto<usize>>(
    data: &'a [T],
    indices: &'a [I],
    indptr: &[I],
    n_genes: usize,
) -> PyResult<CellMajor<'a, T, I>> {
    let indptr = indptr
        .iter()
        .map(|&p| to_index(p))
        .collect::<PyResult<Vec<_>>>()?;
    let malformed = indptr.is_empty()
        || indptr[0] != 0
        || indptr.windows(2).any(|w| w[0] > w[1])
        || indptr[indptr.len() - 1] != data.len()
        || indices.len() != data.len();
    if malformed {
        return Err(PyValueError::new_err(
            "the CSR buffers disagree: indptr is not monotone or does not match \
             data and indices",
        ));
    }
    if indptr.len() - 1 > u32::MAX as usize {
        return Err(PyValueError::new_err(format!(
            "{} cells is past the u32 cell index Sanity stores",
            indptr.len() - 1
        )));
    }
    Ok(CellMajor {
        data,
        indices,
        indptr,
        n_genes,
    })
}

/// Transpose the candidate genes out of the cell-major CSR.
///
/// Two passes over the rows, count then fill, into flat buffers. Walking the
/// cells in order leaves every gene's cell indices strictly ascending, as
/// [`CountMatrix::new`] wants. Stored zeros are dropped. The first pass also
/// sums every row over *all* genes, so a gene subset keeps the library sizes
/// of the full matrix.
///
/// Sequential: one pass over the non-zeros against a Sanity fit of every
/// kept gene. Not measured against a parallel transpose.
///
/// ### Params
///
/// * `x` - The counts
/// * `genes` - Candidate genes, as CSR columns; their order is the row order
///   of the output
///
/// ### Returns
///
/// The gene-major counts over `genes` and the per-cell totals, or a
/// `ValueError` on a repeated or out-of-range gene, a column past `n_genes`, or
/// a count that is not a non-negative integer within `u32`.
fn gene_major<T: Count, I: Copy + TryInto<usize>>(
    x: &CellMajor<'_, T, I>,
    genes: &[usize],
) -> PyResult<(CountMatrix, Vec<f64>)> {
    let n_cells = x.indptr.len() - 1;
    let mut slot = vec![NO_SLOT; x.n_genes];
    for (row, &g) in genes.iter().enumerate() {
        match slot.get_mut(g) {
            Some(s) if *s == NO_SLOT => *s = row as u32,
            Some(_) => {
                return Err(PyValueError::new_err(format!("gene {g} is listed twice")));
            }
            None => {
                return Err(PyValueError::new_err(format!(
                    "gene {g} is past the {} genes",
                    x.n_genes
                )));
            }
        }
    }

    let n_rows = genes.len();
    let mut indptr = vec![0usize; n_rows + 1];
    let mut totals = vec![0.0f64; n_cells];
    for (cell, total) in totals.iter_mut().enumerate() {
        let (start, end) = (x.indptr[cell], x.indptr[cell + 1]);
        for (&g, &v) in x.indices[start..end].iter().zip(&x.data[start..end]) {
            let gene = to_index(g)?;
            let s = *slot.get(gene).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "the sparse matrix has column {gene} past its {} genes",
                    x.n_genes
                ))
            })?;
            let v = v.to_f64();
            if !(v.is_finite() && v >= 0.0 && v.fract() == 0.0 && v <= u32::MAX as f64) {
                return Err(PyValueError::new_err(format!(
                    "count {v} at cell {cell}, gene {gene} is not a non-negative \
                     integer. Sanity wants raw UMI counts; pick them with `layer=`"
                )));
            }
            *total += v;
            if s != NO_SLOT && v > 0.0 {
                indptr[s as usize + 1] += 1;
            }
        }
    }
    for i in 0..n_rows {
        indptr[i + 1] += indptr[i];
    }

    let nnz = indptr[n_rows];
    let mut cursor = indptr[..n_rows].to_vec();
    let mut indices = vec![0u32; nnz];
    let mut values = vec![0u32; nnz];
    for cell in 0..n_cells {
        let (start, end) = (x.indptr[cell], x.indptr[cell + 1]);
        for (&g, &v) in x.indices[start..end].iter().zip(&x.data[start..end]) {
            // Checked in the first pass.
            let s = slot[to_index(g)?];
            let v = v.to_f64();
            if s == NO_SLOT || v == 0.0 {
                continue;
            }
            let at = &mut cursor[s as usize];
            indices[*at] = cell as u32;
            values[*at] = v as u32;
            *at += 1;
        }
    }
    let counts = CountMatrix::new(indices, values, indptr, n_cells).map_err(BErr::from)?;
    Ok((counts, totals))
}

/// [`gene_major`] at one pair of scipy dtypes, off the interpreter.
///
/// ### Params
///
/// * `py` - Attached interpreter token
/// * `data`, `indices`, `indptr` - The CSR buffers
/// * `n_genes` - Number of columns
/// * `genes` - Candidate genes
///
/// ### Returns
///
/// As [`gene_major`].
fn gene_major_typed<T, I>(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    indices: &Bound<'_, PyAny>,
    indptr: &Bound<'_, PyAny>,
    n_genes: usize,
    genes: &[usize],
) -> PyResult<(CountMatrix, Vec<f64>)>
where
    T: Count,
    I: Copy + TryInto<usize> + Element + Sync,
{
    let data = data.extract::<PyReadonlyArray1<T>>()?;
    let indices = indices.extract::<PyReadonlyArray1<I>>()?;
    let indptr = indptr.extract::<PyReadonlyArray1<I>>()?;
    let x = cell_major(slice(&data)?, slice(&indices)?, slice(&indptr)?, n_genes)?;
    py.detach(|| gene_major(&x, genes))
}

/// Whether `a` is a one-dimensional array of `T`.
///
/// ### Params
///
/// * `a` - Any Python object
///
/// ### Returns
///
/// `true` if it extracts as a `PyReadonlyArray1<T>`.
fn is_array<T: Element>(a: &Bound<'_, PyAny>) -> bool {
    a.extract::<PyReadonlyArray1<T>>().is_ok()
}

/// [`gene_major_typed`] at the dtype of `data`, for one index dtype.
///
/// ### Params
///
/// * `py` - Attached interpreter token
/// * `data`, `indices`, `indptr` - The CSR buffers
/// * `n_genes` - Number of columns
/// * `genes` - Candidate genes
///
/// ### Returns
///
/// As [`gene_major`], or a `TypeError` on a value dtype without a [`Count`].
fn read_values<I: Copy + TryInto<usize> + Element + Sync>(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    indices: &Bound<'_, PyAny>,
    indptr: &Bound<'_, PyAny>,
    n_genes: usize,
    genes: &[usize],
) -> PyResult<(CountMatrix, Vec<f64>)> {
    macro_rules! try_dtypes {
        ($($t:ty),*) => {$(
            if is_array::<$t>(data) {
                return gene_major_typed::<$t, I>(py, data, indices, indptr, n_genes, genes);
            }
        )*};
    }
    try_dtypes!(f32, f64, i32, i64, u16, u32);
    Err(PyTypeError::new_err(
        "count data must be float32, float64, int32, int64, uint16 or uint32",
    ))
}

/// Read the counts out of borrowed CSR buffers of any supported dtype.
///
/// ### Params
///
/// * `py` - Attached interpreter token
/// * `data` - CSR values, `float32`, `float64`, `int32`, `int64`, `uint16`
///   or `uint32`
/// * `indices` - CSR columns, `int32` or `int64`
/// * `indptr` - CSR row offsets, the dtype of `indices`
/// * `n_genes` - Number of columns
/// * `genes` - Candidate genes, as CSR columns
///
/// ### Returns
///
/// As [`gene_major`], or a `TypeError` on another dtype.
fn read_counts(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    indices: &Bound<'_, PyAny>,
    indptr: &Bound<'_, PyAny>,
    n_genes: usize,
    genes: &[usize],
) -> PyResult<(CountMatrix, Vec<f64>)> {
    if is_array::<i32>(indices) {
        read_values::<i32>(py, data, indices, indptr, n_genes, genes)
    } else {
        read_values::<i64>(py, data, indices, indptr, n_genes, genes)
    }
}

/// Sanity over the candidates, storing only the genes Bonsai's ingest keeps.
///
/// ### Params
///
/// * `counts` - Gene-major counts over the candidates
/// * `totals` - Total UMIs per cell over all genes
/// * `sp` - Sanity parameters
/// * `ingest` - The ingest knobs the keep test mirrors
/// * `gpu` - Run Sanity on the GPU
///
/// ### Returns
///
/// The kept genes, with `genes` indexing the candidates, or
/// [`BonsaiErrors::NoFeaturesRetained`] if none is kept.
fn select<T: Float>(
    counts: &CountMatrix,
    totals: &[f64],
    sp: SanityParams,
    ingest: IngestParams,
    gpu: bool,
) -> Result<SanityOutput<T>, BErr> {
    let keep = |g: GeneView<'_>| {
        sanity_gene_passes_as::<T>(g.log_fold_changes, g.error_bars, g.variance, &ingest)
    };
    let out = run_sanity_select::<T, _>(counts, totals, sp, gpu, keep)?;
    if out.n_genes == 0 {
        return Err(BonsaiErrors::NoFeaturesRetained {
            n_features: counts.n_genes(),
            threshold: ingest.min_signal_to_noise,
        }
        .into());
    }
    Ok(out)
}

/// [`bonsai_cell_major`] at one float type, from the transposed counts on.
///
/// ### Params
///
/// * `py` - Attached interpreter token
/// * `counts` - Gene-major counts over the candidates
/// * `totals` - Total UMIs per cell over all genes
/// * `genes` - Candidate genes, as CSR columns
/// * `sp`, `bp` - Sanity and Bonsai parameters
/// * `gpu` - Run Sanity on the GPU
/// * `verbosity` - How much the tree search prints
///
/// ### Returns
///
/// As [`bonsai_cell_major`].
#[allow(clippy::too_many_arguments)]
fn chain_cell_major<'py, T: Float>(
    py: Python<'py>,
    counts: &CountMatrix,
    totals: &[f64],
    genes: &[usize],
    sp: SanityParams,
    bp: BonsaiParams,
    gpu: bool,
    verbosity: Verbosity,
) -> PyResult<Bound<'py, PyDict>> {
    let (res, rows) = py.detach(|| -> Result<_, BErr> {
        let out = select::<T>(counts, totals, sp, bp.ingest, gpu)?;
        let (res, rows, _) = tree_from_sanity(&out, bp, verbosity)?;
        Ok((res, rows))
    })?;
    // `rows` index the candidates; map them back to CSR columns.
    let features: Vec<usize> = rows.iter().map(|&r| genes[r]).collect();
    let mut used = vec![false; genes.len()];
    rows.iter().for_each(|&r| used[r] = true);
    let dropped = genes
        .iter()
        .zip(&used)
        .filter(|&(_, &u)| !u)
        .map(|(&g, _)| g)
        .collect();
    result_out(py, res, features, dropped)
}

/// The caller's cell totals if given, else the row sums.
///
/// ### Params
///
/// * `row_sums` - Row sums over every column, from [`gene_major`]
/// * `given` - Caller-supplied totals, or `None`
///
/// ### Returns
///
/// The totals, or a `ValueError` if `given` is not one per cell.
fn totals_or(row_sums: Vec<f64>, given: Option<&PyReadonlyArray1<'_, f64>>) -> PyResult<Vec<f64>> {
    let Some(given) = given else {
        return Ok(row_sums);
    };
    let given = slice(given)?;
    if given.len() != row_sums.len() {
        return Err(PyValueError::new_err(format!(
            "cell_totals has {} entries for {} cells",
            given.len(),
            row_sums.len()
        )));
    }
    Ok(given.to_vec())
}

/// Pack a selected Sanity run, with its genes as CSR columns.
///
/// ### Params
///
/// * `py` - Attached interpreter token
/// * `out` - The run, `genes` indexing the candidates
/// * `genes` - Candidate genes, as CSR columns
///
/// ### Returns
///
/// As `run::sanity_dict`, plus `genes`.
fn sanity_kept<'py, T: Float>(
    py: Python<'py>,
    out: SanityOutput<T>,
    genes: &[usize],
) -> PyResult<Bound<'py, PyDict>> {
    let cols: Vec<i64> = out.genes.iter().map(|&r| genes[r] as i64).collect();
    let d = sanity_dict(py, out)?;
    d.set_item("genes", cols.into_pyarray(py))?;
    Ok(d)
}

/// The candidate genes as `usize`.
///
/// ### Params
///
/// * `genes` - `uint32` CSR columns
///
/// ### Returns
///
/// The widened indices, or a `ValueError` unless contiguous.
fn gene_vec(genes: &PyReadonlyArray1<'_, u32>) -> PyResult<Vec<usize>> {
    Ok(slice(genes)?.iter().map(|&g| g as usize).collect())
}

//////////////
// Bindings //
//////////////

/// Counts to tree from a cell-major CSR: Sanity, S5, then Bonsai.
///
/// ### Params
///
/// * `data` - CSR values, raw integral counts, any dtype [`read_counts`]
///   takes
/// * `indices` - CSR columns, `int32` or `int64`
/// * `indptr` - CSR row offsets, the dtype of `indices`
/// * `n_genes` - Number of columns
/// * `genes` - `uint32` candidate columns, no duplicates
/// * `cell_totals` - Total UMIs per cell, `None` for the row sums over every
///   column
/// * `rule`, `fixed_variance` - As `run::sanity_params`
/// * `double` - `float64` storage instead of `float32`
/// * `gpu` - Run Sanity on the GPU, see [`crate::gpu`]
/// * `start`, `search`, `min_snr`, `max_amp`, `reroot` - As `run::params`
/// * `verbose` - As `run::bonsai` for the tree search, and passed to Sanity
///
/// ### Returns
///
/// The dict `convert::result_out` builds. `features` and `dropped` are CSR
/// columns; `dropped` is every candidate not in `features`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn bonsai_cell_major<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    indices: &Bound<'py, PyAny>,
    indptr: &Bound<'py, PyAny>,
    n_genes: usize,
    genes: PyReadonlyArray1<'py, u32>,
    cell_totals: Option<PyReadonlyArray1<'py, f64>>,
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
    let sp = sanity_params(rule, fixed_variance, verbose)?;
    let bp = params(start, search, min_snr, max_amp, reroot)?;
    let verbosity = parse_verbosity_level(verbose);
    let genes = gene_vec(&genes)?;
    let (counts, totals) = read_counts(py, data, indices, indptr, n_genes, &genes)?;
    let totals = totals_or(totals, cell_totals.as_ref())?;
    if double {
        chain_cell_major::<f64>(py, &counts, &totals, &genes, sp, bp, gpu, verbosity)
    } else {
        chain_cell_major::<f32>(py, &counts, &totals, &genes, sp, bp, gpu, verbosity)
    }
}

/// Sanity from a cell-major CSR, keeping only the genes Bonsai would use.
///
/// ### Params
///
/// * `data`, `indices`, `indptr`, `n_genes`, `genes`, `cell_totals` - As [`bonsai_cell_major`]
/// * `rule`, `fixed_variance` - As `run::sanity_params`
/// * `double` - `float64` storage instead of `float32`
/// * `gpu` - Run Sanity on the GPU, see [`crate::gpu`]
/// * `min_snr`, `max_amp` - The ingest knobs the keep test mirrors
/// * `verbose` - Passed to Sanity
///
/// ### Returns
///
/// The dict `run::sanity_dict` builds over the kept genes, plus `genes`, their
/// CSR columns.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn sanity_cell_major<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    indices: &Bound<'py, PyAny>,
    indptr: &Bound<'py, PyAny>,
    n_genes: usize,
    genes: PyReadonlyArray1<'py, u32>,
    cell_totals: Option<PyReadonlyArray1<'py, f64>>,
    rule: &str,
    fixed_variance: Option<f64>,
    double: bool,
    gpu: bool,
    min_snr: Option<f64>,
    max_amp: Option<f64>,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    check(gpu)?;
    let sp = sanity_params(rule, fixed_variance, verbose)?;
    let ingest = params("linkage", "approximate", min_snr, max_amp, false)?.ingest;
    let genes = gene_vec(&genes)?;
    let (counts, totals) = read_counts(py, data, indices, indptr, n_genes, &genes)?;
    let totals = totals_or(totals, cell_totals.as_ref())?;
    if double {
        let out = py.detach(|| select::<f64>(&counts, &totals, sp, ingest, gpu))?;
        sanity_kept(py, out, &genes)
    } else {
        let out = py.detach(|| select::<f32>(&counts, &totals, sp, ingest, gpu))?;
        sanity_kept(py, out, &genes)
    }
}
