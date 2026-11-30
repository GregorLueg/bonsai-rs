"""`bonsai_rs.anndata` against `bonsai_from_counts` on the same counts.

The numerics are tested in `test_core.py`; this checks the AnnData glue: the
layer read, the one transpose, the gene subset and the keep test that stands
in for the full S5 path.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

anndata = pytest.importorskip("anndata")

import bonsai_rs as bs  # noqa: E402

gpu = pytest.mark.skipif(not bs.gpu_available(), reason="no GPU adapter here")


@pytest.fixture(scope="module")
def adata(counts: bs.SimulatedCounts) -> "anndata.AnnData":
    """The 64-cell, 300-gene simulation as cells x genes, counts in a layer."""
    n_cells, n_genes = counts.counts.shape
    ad = anndata.AnnData(
        X=sparse.csr_matrix(counts.counts.astype(np.float32)),
        obs=pd.DataFrame(index=[f"cell{i}" for i in range(n_cells)]),
        var=pd.DataFrame(index=[f"g{i}" for i in range(n_genes)]),
    )
    ad.layers["counts"] = ad.X.copy()
    return ad


@pytest.fixture(scope="module")
def reference(counts: bs.SimulatedCounts) -> bs.BonsaiResult:
    return bs.bonsai_from_counts(counts.counts)


def _same_tree(got: bs.BonsaiResult, want: bs.BonsaiResult) -> None:
    assert got.loglik == want.loglik
    np.testing.assert_array_equal(got.tree.parent, want.tree.parent)
    np.testing.assert_array_equal(got.tree.branch, want.tree.branch)
    np.testing.assert_array_equal(got.features, want.features)


@pytest.mark.parametrize("layer", ["counts", None])
def test_matches_bonsai_from_counts(adata, reference, layer):
    res = bs.anndata.bonsai(adata, layer=layer)
    _same_tree(res.result, reference)
    assert list(res.genes_used) == [f"g{i}" for i in reference.features]
    assert len(res.genes_used) + len(res.genes_dropped) == adata.n_vars


def test_supplied_cell_totals_match(adata, counts):
    want = bs.bonsai_from_counts(counts.counts, cell_totals=counts.cell_totals)
    totals = pd.Series(counts.cell_totals, index=adata.obs_names)
    _same_tree(bs.anndata.bonsai(adata, cell_totals=totals[::-1]).result, want)


@pytest.mark.parametrize(
    "fmt", [sparse.csc_matrix, sparse.csr_array, np.asarray], ids=str
)
def test_other_layouts_match(adata, reference, fmt):
    ad = adata.copy()
    ad.layers["counts"] = fmt(ad.layers["counts"].toarray().astype(np.int64))
    _same_tree(bs.anndata.bonsai(ad).result, reference)


@pytest.mark.parametrize(
    "dtype", [np.float64, np.int32, np.int64, np.uint16, np.uint32, np.uint8], ids=str
)
def test_count_dtypes_match(adata, dtype):
    # Capped so every dtype holds the counts exactly.
    ad = adata.copy()
    capped = ad.layers["counts"].minimum(255).astype(np.float32)
    ad.layers["counts"] = capped
    want = bs.anndata.bonsai(ad).result
    ad.layers["counts"] = capped.astype(dtype)
    _same_tree(bs.anndata.bonsai(ad).result, want)


def test_non_canonical_csr_matches(adata, reference):
    # Every count split into two duplicate entries, each row's columns reversed.
    csr = adata.layers["counts"]
    rows = np.repeat(np.arange(csr.shape[0]), np.diff(csr.indptr))
    half = np.floor(csr.data / 2)
    r = np.concatenate([rows, rows])
    c = np.concatenate([csr.indices, csr.indices])
    v = np.concatenate([half, csr.data - half]).astype(np.float32)
    order = np.lexsort((-c, r))
    indptr = np.zeros(csr.shape[0] + 1, dtype=np.int32)
    np.cumsum(np.bincount(r, minlength=csr.shape[0]), out=indptr[1:])
    messy = sparse.csr_matrix((v[order], c[order], indptr), shape=csr.shape)
    assert not messy.has_canonical_format
    ad = adata.copy()
    ad.layers["counts"] = messy
    _same_tree(bs.anndata.bonsai(ad).result, reference)


def test_int64_indices_match(adata, reference):
    csr = adata.layers["counts"]
    ad = adata.copy()
    # `csr_matrix` downcasts int64 indices that fit in int32; `csr_array` keeps them.
    ad.layers["counts"] = sparse.csr_array(
        (
            csr.data.astype(np.float64),
            csr.indices.astype(np.int64),
            csr.indptr.astype(np.int64),
        ),
        shape=csr.shape,
    )
    assert ad.layers["counts"].indices.dtype == np.int64
    _same_tree(bs.anndata.bonsai(ad).result, reference)


def test_raw_resolution(adata, reference):
    ad = adata.copy()
    ad.raw = ad
    ad.X = ad.X * 0.5
    _same_tree(bs.anndata.bonsai(ad, layer="raw").result, reference)
    # A layer called "raw" wins over adata.raw.
    ad.layers["raw"] = ad.X.copy()
    with pytest.raises(ValueError, match="layer="):
        bs.anndata.bonsai(ad, layer="raw")


def test_missing_layer_lists_the_layers(adata):
    with pytest.raises(ValueError, match=r"\['counts'\]"):
        bs.anndata.bonsai(adata, layer="spliced")


def test_non_integral_counts_are_rejected(adata):
    ad = adata.copy()
    ad.X = (ad.X * (1.0 / 3.0)).astype(np.float32)
    with pytest.raises(ValueError, match="layer="):
        bs.anndata.bonsai(ad, layer=None)


def test_gene_subset_matches(adata, counts):
    keep = np.arange(0, adata.n_vars, 2)
    want = bs.bonsai_from_counts(
        counts.counts[:, keep], cell_totals=counts.counts.sum(axis=1).astype(float)
    )
    names = [f"g{i}" for i in keep[::-1]]
    mask = np.isin(np.arange(adata.n_vars), keep)
    # Matched by index, not order; nullable boolean, as scanpy may store it.
    series = pd.Series(mask, index=adata.var_names, dtype="boolean")[::-1]
    for genes in (names, mask, series):
        res = bs.anndata.bonsai(adata, genes=genes)
        assert res.result.loglik == want.loglik
        np.testing.assert_array_equal(res.result.features, keep[want.features])
        assert set(res.genes_used) | set(res.genes_dropped) == set(names)


def test_bad_genes_are_rejected(adata):
    with pytest.raises(ValueError, match="not in var_names"):
        bs.anndata.bonsai(adata, genes=["g0", "nope"])
    with pytest.raises(ValueError, match="twice"):
        bs.anndata.bonsai(adata, genes=["g0", "g0"])
    mask = pd.Series(True, index=adata.var_names, dtype="boolean")
    mask.iloc[3] = pd.NA
    with pytest.raises(ValueError, match="missing values"):
        bs.anndata.bonsai(adata, genes=mask)
    with pytest.raises(ValueError, match="missing values"):
        bs.anndata.bonsai(adata, genes=pd.Series(True, index=adata.var_names[1:]))


def test_nodes_table_and_newick(adata):
    before = set(adata.layers), adata.obsm.keys(), adata.uns.keys()
    res = bs.anndata.bonsai(adata)
    assert (set(adata.layers), adata.obsm.keys(), adata.uns.keys()) == before

    nodes, tree = res.nodes, res.result.tree
    assert list(nodes.columns) == [
        "node",
        "parent",
        "branch",
        "is_leaf",
        "cell_id",
        "n_cells",
    ]
    assert len(nodes) == tree.n_nodes
    assert nodes["is_leaf"].sum() == adata.n_obs
    assert nodes["is_leaf"].iloc[: adata.n_obs].all()
    assert list(nodes["cell_id"].iloc[: adata.n_obs]) == list(adata.obs_names)
    assert nodes["cell_id"].iloc[adata.n_obs :].isna().all()
    assert nodes["parent"].isna().sum() == 1
    assert nodes["parent"].fillna(-1).to_numpy().tolist() == tree.parent.tolist()

    newick = res.to_newick()
    assert "cell0:" in newick and newick.endswith(";")


def test_sanity_keeps_the_bonsai_genes(adata, counts, reference):
    post = bs.anndata.sanity(adata)
    full = bs.sanity(counts.counts)
    cols = adata.var_names.get_indexer(post.genes)
    assert list(cols) == list(reference.features)
    np.testing.assert_array_equal(
        post.result.log_fold_changes, full.log_fold_changes[:, cols]
    )
    np.testing.assert_array_equal(post.result.error_bars, full.error_bars[:, cols])
    assert list(post.cell_names) == list(adata.obs_names)


@gpu
def test_gpu_recovers_the_simulated_tree(adata, counts):
    res = bs.anndata.bonsai(adata, cell_totals=counts.cell_totals, gpu=True)
    assert bs.robinson_foulds(res.result.tree, counts.tree) == 0
