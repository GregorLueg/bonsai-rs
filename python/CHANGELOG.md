# News

## 0.4.1

Vendors `bonsai-rs` 0.5.0 with `ann-search-rs` 0.14.0.

- Linux aarch64 wheels. No change in results.
- Above 4,096 cells the starting tree can differ at the same seed.

## 0.4.0

Vendors `bonsai-rs` 0.4.0.

**Breaking**

- `reroot` defaults to `False`, as in the Rust crate. The root, and so the
  node order, differs from 0.3.3 unless you pass `reroot=True`; the
  likelihood does not.

**New**

- `bs.anndata.bonsai(adata)` and `bs.anndata.sanity(adata)`, with the
  `anndata` extra. Counts come straight from a layer, float or integer, and
  Sanity keeps only the genes Bonsai uses, the same genes as
  `bonsai_from_counts` at the same `dtype`. `genes` takes names, a boolean
  mask or a boolean Series such as `adata.var["highly_variable"]`. `adata` is
  left untouched; the result carries cell and gene names and a pandas `nodes`
  table.

## 0.3.3

Vendors `bonsai-rs` 0.3.3: a faster Ward linkage start.

## 0.3.2

Vendors `bonsai-rs` 0.3.2 with `ann-search-rs` 0.13.0. Same trees at the same seed.

## 0.3.1

Vendors `bonsai-rs` 0.3.1 with new `ann-search-rs`.

## 0.3.0

Vendors `bonsai-rs` 0.3.0 and `sanity-sc-rs` 0.4.0, on cubecl 0.11.

- No change to the Python API. `gpu=True` goes through cubecl 0.11's client.
- Above 4,096 cells the starting tree's neighbour graph comes back exact, so
  trees at that size differ from 0.2.2, inside the search's run-to-run spread;
  see the core crate's changelog.

## 0.2.2

Vendors `bonsai-rs` 0.2.2 and `sanity-sc-rs` 0.3.0.

- Takes in the massive speed improvements that the new version of Sanity is
  offering.

## 0.2.1

Vendors `bonsai-rs` 0.2.1 and `sanity-sc-rs` 0.2.1.

- `verbose` reaches Sanity as well as the tree search: `1` prints a header and
  progress over the genes, `2` adds the per-batch stage split on the GPU. `sanity`
  takes it too. `0`, the default, prints nothing.

## 0.2.0

Vendors `bonsai-rs` 0.2.0.

- **Breaking:** `backbone` removed. It lost to the plain search on every dataset
  measured; see the core crate's changelog.
- `BonsaiResult.plot()` draws the radial tree; matplotlib comes with the `plot`
  extra.
- The search is faster, and SPR is close to linear in the cell count. Trees
  differ from 0.1 within the run-to-run spread; see the core crate's
  changelog.

## 0.1.1

Vendors `bonsai-rs` 0.1.1 and `sanity-sc-rs` 0.1.0.

- `gpu=True` on `sanity` and `bonsai_from_counts` runs Sanity on the GPU
  through wgpu, in `float32`; `gpu_available()` says whether one can be
  reached. Asking for it where none is raises rather than falling back. The
  tree search stays on the CPU.
- `search="approximate"` (the default) or `"exact"` on `bonsai`,
  `bonsai_from_counts` and `backbone`. Exact runs SPR and NNI as the paper
  specifies them; approximate revisits only what the last moves touched.
- Feature selection defaults to the paper's signal-to-noise threshold of 1,
  up from 0.25, so a default run sees the gene panel the published method
  would. Trees on the same input change accordingly.
- The search is faster: see the core crate's changelog.

## 0.1.0

First release, vendoring `bonsai-rs` 0.1.0 and `sanity-sc-rs` 0.0.1.

- `bonsai_from_counts`: raw UMI counts to tree, Sanity included, without the
  posteriors leaving Rust. Dense numpy or any scipy sparse input.
- `sanity`, `from_sanity` and `bonsai` for the same chain one step at a time,
  or for means and error bars from elsewhere. `backbone` for large datasets.
- Tree helpers: Newick in and out, equal-daylight, equal-angle and dendrogram
  layouts with an optional hyperbolic projection, clustering, path distances
  and Robinson-Foulds.
- `datasets.simulate` and `datasets.simulate_counts`, both on a known tree.
