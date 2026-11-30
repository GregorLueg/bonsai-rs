"""Sanity and Bonsai on `AnnData`, cells x genes as scanpy keeps them.

The counts are read straight out of the layer's CSR buffers: Rust transposes
the candidate genes once into the gene-major matrix Sanity wants, and Sanity
only stores the genes that pass Bonsai's ingest filters. ``adata`` is never
written to; the result is a frozen record. Scanpy itself is never imported.

    >>> res = bs.anndata.bonsai(adata)
    >>> res.nodes.head()
    >>> res.to_newick()

Imported on first access of ``bonsai_rs.anndata``, so `anndata` stays an
optional dependency.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from anndata import AnnData
from beartype import beartype
from scipy import sparse

from . import _bonsai_rs as _core
from ._types import BonsaiResult, SanityResult
from .core import Search, Start, VarianceRule, _result
from .tree import to_newick

# Value dtypes the Rust reader takes as they are.
_NATIVE_DTYPES = (np.float32, np.float64, np.int32, np.int64, np.uint16, np.uint32)

###########
# Records #
###########


@dataclass(frozen=True, eq=False)
class AnnDataBonsai:
    """A Bonsai tree over the cells of an `AnnData`.

    Attributes:
        result: The reconstruction. Its ``features`` and ``dropped`` index
            the genes of the layer; ``dropped`` is every candidate gene left
            out, for whatever reason.
        cell_names: ``obs_names``, in leaf order: leaf ``i`` is cell ``i``.
        genes_used: Names of the genes the tree was built on, in var order.
        genes_dropped: The candidate genes left out: no counts, ill
            conditioned Sanity posteriors, or a signal-to-noise below
            ``min_signal_to_noise``.
        nodes: One row per node, leaves first: ``node``, ``parent`` (``<NA>``
            for the root), ``branch``, ``is_leaf``, ``cell_id`` (``<NA>`` for
            the inferred ancestors) and ``n_cells`` (1 for a leaf, ``<NA>``
            for an ancestor).
    """

    result: BonsaiResult
    cell_names: pd.Index
    genes_used: pd.Index
    genes_dropped: pd.Index
    nodes: pd.DataFrame

    @beartype
    def to_newick(self) -> str:
        """The tree as Newick, leaves labelled by cell name."""
        return to_newick(self.result.tree, [str(c) for c in self.cell_names])


@dataclass(frozen=True, eq=False)
class AnnDataSanity:
    """Sanity posteriors over the genes Bonsai would keep.

    Attributes:
        result: The posteriors, cells x kept genes.
        cell_names: ``obs_names``, the rows of every matrix in ``result``.
        genes: Names of the kept genes, the columns, in var order.
    """

    result: SanityResult
    cell_names: pd.Index
    genes: pd.Index


###########
# Helpers #
###########


@beartype
def _counts(adata: AnnData, layer: str | None) -> tuple[sparse.csr_matrix, pd.Index]:
    """The count matrix as a canonical CSR, and its gene names.

    A layer of that name wins over ``"raw"``, which otherwise means
    ``adata.raw.X``. CSR with `float32`, `float64`, `int32`, `int64`,
    `uint16` or `uint32` data passes through uncopied; anything else costs one
    conversion.

    Raises:
        ValueError: If the layer does not exist.
        TypeError: If the matrix is neither sparse nor a NumPy array.
    """
    match layer:
        case None:
            x, var_names = adata.X, adata.var_names
        case str() if layer in adata.layers:
            x, var_names = adata.layers[layer], adata.var_names
        case "raw" if adata.raw is not None:
            x, var_names = adata.raw.X, adata.raw.var_names
        case _:
            # Recent anndata lists X among the layers as `None`, and types
            # `Layers.__iter__` wrongly, hence the ignore.
            names = [k for k in adata.layers if k is not None]  # ty: ignore[not-iterable]
            raise ValueError(
                f"No layers[{layer!r}]. Layers are {names}; "
                "`layer=None` reads X, `layer='raw'` reads adata.raw.X."
            )
    if not isinstance(x, np.ndarray | sparse.spmatrix | sparse.sparray):
        raise TypeError(
            f"The counts are a {type(x).__name__}; load them into memory as a "
            "scipy sparse matrix or a NumPy array."
        )
    # Shares the buffers of a CSR matrix or array; converts anything else.
    csr = sparse.csr_matrix(x)
    if not csr.has_canonical_format:
        csr = csr.copy()
        csr.sum_duplicates()
    if csr.dtype not in _NATIVE_DTYPES:
        csr = sparse.csr_matrix(
            (csr.data.astype(np.float32), csr.indices, csr.indptr), shape=csr.shape
        )
    return csr, var_names


@beartype
def _gene_indices(
    genes: Sequence[str] | np.ndarray | pd.Index | pd.Series | None, var_names: pd.Index
) -> np.ndarray:
    """Ascending 0-based `uint32` genes from names, a boolean mask or a boolean
    Series over `var_names`, all when `None`.

    Raises:
        ValueError: On an unknown or repeated name, or a mask of the wrong length.
    """
    if genes is None:
        return np.arange(len(var_names), dtype=np.uint32)
    if isinstance(genes, pd.Series) and pd.api.types.is_bool_dtype(genes.dtype):
        # Matched to var_names by index, as `adata.var["highly_variable"]` is.
        aligned = genes.reindex(var_names)
        if aligned.isna().any():
            raise ValueError(
                "The gene mask has missing values or misses some var_names."
            )
        return np.flatnonzero(aligned.to_numpy(dtype=bool)).astype(np.uint32)
    if isinstance(genes, np.ndarray) and genes.dtype == bool:
        if genes.shape != (len(var_names),):
            raise ValueError(f"The gene mask needs {len(var_names)} entries.")
        return np.flatnonzero(genes).astype(np.uint32)
    idx = var_names.get_indexer(list(genes))
    if (idx < 0).any():
        missing = [g for g, i in zip(genes, idx, strict=True) if i < 0][:5]
        raise ValueError(f"Genes not in var_names, e.g. {missing}.")
    if np.unique(idx).size != idx.size:
        raise ValueError("`genes` lists a gene twice.")
    return np.sort(idx).astype(np.uint32)


@beartype
def _cell_totals(
    adata: AnnData, cell_totals: np.ndarray | pd.Series | None
) -> np.ndarray | None:
    """Caller totals as contiguous `float64`, a Series aligned to `obs_names`.

    Raises:
        ValueError: Unless one finite, positive total per cell.
    """
    if cell_totals is None:
        return None
    if isinstance(cell_totals, pd.Series):
        # Aligned by label, not position; unmatched cells become NaN below.
        cell_totals = cell_totals.reindex(adata.obs_names)
    t = np.ascontiguousarray(np.asarray(cell_totals, dtype=np.float64).ravel())
    if t.shape != (adata.n_obs,) or not (np.isfinite(t) & (t > 0)).all():
        raise ValueError(
            f"`cell_totals` needs {adata.n_obs} finite, positive values; "
            "a Series is matched to obs_names by its index."
        )
    return t


@beartype
def _nodes(result: BonsaiResult, cell_names: pd.Index) -> pd.DataFrame:
    """The node table: leaves first, carrying the cell names, the root's
    parent `<NA>`."""
    tree = result.tree
    n_nodes, n_leaves = tree.n_nodes, tree.n_leaves
    n_anc = n_nodes - n_leaves
    parent = pd.array(tree.parent, dtype="Int64")
    parent[tree.parent < 0] = pd.NA
    return pd.DataFrame(
        {
            "node": np.arange(n_nodes, dtype=np.int64),
            "parent": parent,
            "branch": np.asarray(tree.branch, dtype=np.float64),
            "is_leaf": np.arange(n_nodes) < n_leaves,
            "cell_id": pd.array(
                [*map(str, cell_names), *([None] * n_anc)], dtype="string"
            ),
            "n_cells": pd.array([*([1] * n_leaves), *([None] * n_anc)], dtype="Int64"),
        }
    )


###############
# Entry point #
###############


@beartype
def bonsai(
    adata: AnnData,
    *,
    layer: str | None = "counts",
    genes: Sequence[str] | np.ndarray | pd.Index | pd.Series | None = None,
    cell_totals: np.ndarray | pd.Series | None = None,
    variance_rule: VarianceRule = "marginalise",
    fixed_variance: float | None = None,
    dtype: type[np.float32] | type[np.float64] = np.float32,
    gpu: bool = False,
    start: Start = "linkage",
    search: Search = "approximate",
    min_signal_to_noise: float | None = None,
    max_amplification: float | None = None,
    reroot: bool = False,
    verbose: int = 0,
) -> AnnDataBonsai:
    """Raw counts in an `AnnData` to a Bonsai tree over its cells.

    `bonsai_from_counts` on a layer: Sanity, the S5 conversion and the tree
    search, all in Rust. Sanity stores only the genes that would survive
    Bonsai's ingest (the S5 amplification cap and the signal-to-noise floor),
    so no HVG selection is needed and the dense posteriors never exceed kept
    genes x cells. Same tree and loglikelihood as `bonsai_from_counts` on the
    same counts. ``adata`` is not modified.

    Args:
        adata: Annotated data matrix with raw UMI counts.
        layer: Where the counts are. ``None`` reads ``X``, ``"raw"`` reads
            ``adata.raw.X`` unless a layer of that name exists.
        genes: Candidate genes: names, a boolean mask over var, or a boolean
            Series matched to ``var_names`` by its index, such as
            ``adata.var["highly_variable"]``. ``None`` considers every gene;
            only those passing the filters are used.
        cell_totals: Total UMIs per cell. A Series is matched to
            ``obs_names`` by its index. ``None`` sums each cell over every
            gene of the layer, also when ``genes`` is a subset. Pass this if
            the layer itself is a gene subset.
        variance_rule: As `sanity`.
        fixed_variance: As `sanity`.
        dtype: As `sanity`.
        gpu: As `sanity`. Only Sanity runs on the GPU. The keep test then sees
            ``float32`` posteriors, so a gene sitting on a threshold can go
            the other way from the CPU run.
        start: As `bonsai`.
        search: As `bonsai`.
        min_signal_to_noise: As `bonsai`.
        max_amplification: As `from_sanity`.
        reroot: As `bonsai`.
        verbose: As `bonsai_from_counts`.

    Returns:
        The tree with cell and gene names attached, and a node table.

    Raises:
        ValueError: On a missing layer, non-integral counts, or an unknown
            gene.
        BonsaiError: If no gene survives, or ``gpu=True`` and no GPU can be
            reached.

    Examples:
        >>> res = bs.anndata.bonsai(adata, layer="counts")
        >>> res.nodes.query("is_leaf").head()
    """
    x, var_names = _counts(adata, layer)
    d = _core.bonsai_cell_major(
        x.data,
        x.indices,
        x.indptr.astype(x.indices.dtype, copy=False),
        x.shape[1],
        _gene_indices(genes, var_names),
        _cell_totals(adata, cell_totals),
        variance_rule,
        fixed_variance,
        dtype is np.float64,
        gpu,
        start,
        search,
        min_signal_to_noise,
        max_amplification,
        reroot,
        verbose,
    )
    result = _result(d)
    cell_names = adata.obs_names
    return AnnDataBonsai(
        result=result,
        cell_names=cell_names,
        genes_used=var_names[result.features],
        genes_dropped=var_names[result.dropped],
        nodes=_nodes(result, cell_names),
    )


@beartype
def sanity(
    adata: AnnData,
    *,
    layer: str | None = "counts",
    genes: Sequence[str] | np.ndarray | pd.Index | pd.Series | None = None,
    cell_totals: np.ndarray | pd.Series | None = None,
    variance_rule: VarianceRule = "marginalise",
    fixed_variance: float | None = None,
    dtype: type[np.float32] | type[np.float64] = np.float32,
    gpu: bool = False,
    min_signal_to_noise: float | None = None,
    max_amplification: float | None = None,
    verbose: int = 0,
) -> AnnDataSanity:
    """Sanity posteriors from an `AnnData`, over the genes Bonsai would keep.

    The first half of `bonsai`: genes failing the S5 amplification cap or the
    signal-to-noise floor are never stored. For every gene, run
    `bonsai_rs.sanity` on the matrix instead. ``adata`` is not modified.

    Args:
        adata: As `bonsai`.
        layer: As `bonsai`.
        genes: As `bonsai`.
        cell_totals: As `bonsai`.
        variance_rule: As `bonsai_rs.sanity`.
        fixed_variance: As `bonsai_rs.sanity`.
        dtype: As `bonsai_rs.sanity`.
        gpu: As `bonsai`.
        min_signal_to_noise: As `bonsai_rs.bonsai`.
        max_amplification: As `from_sanity`.
        verbose: As `bonsai_rs.sanity`.

    Returns:
        The posteriors, cells x kept genes, with their names.

    Raises:
        ValueError: On a missing layer, non-integral counts, or an unknown
            gene.
        BonsaiError: If no gene survives, or ``gpu=True`` and no GPU can be
            reached.
    """
    x, var_names = _counts(adata, layer)
    d = _core.sanity_cell_major(
        x.data,
        x.indices,
        x.indptr.astype(x.indices.dtype, copy=False),
        x.shape[1],
        _gene_indices(genes, var_names),
        _cell_totals(adata, cell_totals),
        variance_rule,
        fixed_variance,
        dtype is np.float64,
        gpu,
        min_signal_to_noise,
        max_amplification,
        verbose,
    )
    return AnnDataSanity(
        result=SanityResult(
            log_fold_changes=d["log_fold_changes"].T,
            error_bars=d["error_bars"].T,
            mean_log_quotient=d["mean_log_quotient"],
            mean_log_quotient_error=d["mean_log_quotient_error"],
            variance=d["variance"],
        ),
        cell_names=adata.obs_names,
        genes=var_names[d["genes"]],
    )
