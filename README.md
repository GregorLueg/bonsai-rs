[![CI](https://github.com/bixverse/bonsai-rs/actions/workflows/test.yml/badge.svg)](https://github.com/bixverse/bonsai-rs/actions/workflows/test.yml)
[![Crates.io](https://img.shields.io/crates/v/bonsai-rs.svg)](https://crates.io/crates/bonsai-rs)
[![docs.rs](https://img.shields.io/docsrs/bonsai-rs)](https://docs.rs/bonsai-rs)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![PyPI](https://img.shields.io/pypi/v/bonsai-rs.svg)](https://pypi.org/project/bonsai-rs/)

# bonsai-rs

Tree representations of high-dimensional data under Brownian motion. A
clean-room Rust implementation of Bonsai: de Groot, Morillo Leonardo, Pachkov
and van Nimwegen, *Bonsai reconstructs tree representations for distortion-free
visualization and exploration of high-dimensional data*, Nature Biotechnology
2026, [doi 10.1038/s41587-026-03220-2](https://doi.org/10.1038/s41587-026-03220-2).

## Why

Every node carries a latent position in feature space; an edge of length `t` is
a Gaussian step of variance `t` per feature. Cells come with their own error
bars. The objective is the marginal likelihood with every internal position
integrated out: Felsenstein's pruning algorithm for continuous traits.

- **Distances hold at every scale**, not just locally. UMAP and tSNE don't
  manage that; PHATE only partly.
- **It consumes uncertainty.** Per-cell per-feature error bars go in and get
  marginalised over.
- **Nothing to tune** until the picture matches your prior.

The catch: it assumes the data is a tree. Cell cycle or dose response still
gets one, and a confident-looking one.

## Input

Means **and** standard deviations per cell per feature, plus a per-feature
variance. Without real error bars it's a different and worse method; the
paper's supplement shows accuracy dropping hard on conventional preprocessing.
For scRNA-seq: Sanity on raw UMI counts, then this.

## Usage

```rust
use bonsai_rs::prelude::*;

// means and sds are row-major [cell][gene]; None estimates the per-gene variance
let out = bonsai::<f32>(&means, &sds, n_cells, n_genes, None, None, Verbosity::Normal)?;
println!("{}", write_newick(&out.tree, &cell_names)?);
```

`out.steps` holds the loglikelihood and wall time after each of the eight
search steps, so a dud run tells you which step did nothing and a slow one
which step took the time. Tune via `BonsaiParams`; `None` takes
the documented defaults. `ingest::prepare` plus `bonsai_prepared` splits ingest
from search, for your own feature selection or several parameter settings on
one ingest. Only after the tree? `BonsaiParams { skip_posteriors: true, .. }`
leaves out the per-node posteriors, `2 * n_nodes * n_features` values that at
100k cells run to gigabytes.

`Verbosity` sets what gets printed while it runs: `Quiet` (the default) prints
nothing, `Normal` one line per step with its loglikelihood, gain and time,
`Detailed` adds progress within the merge, SPR and NNI steps.

### From raw counts

The `sanity` feature pulls in [`sanity-sc-rs`](https://github.com/GregorLueg/sanity-sc-rs)
and adds `ingest::from_sanity_output`: transpose to `[cell][gene]`, undo the
prior shrinkage (S5), drop and report ill-conditioned genes.

```toml
bonsai-rs = { version = "0.5", features = ["sanity"] }
```

Name Sanity through the re-export, `bonsai_rs::sanity_sc_rs`, so its types are
the ones `from_sanity_output` takes, whatever else in your tree depends on
`sanity-sc-rs`.

```rust
use bonsai_rs::prelude::*;
use bonsai_rs::sanity_sc_rs::sanity;

let post = sanity::<f32>(&counts, &cell_totals, None)?;
let lik = from_sanity_output(&post, None)?;
let out = bonsai(
    &lik.means,
    &lik.sds,
    lik.n_cells,
    lik.features.len(),
    Some(&lik.variances),
    None,
    Verbosity::Quiet,
)?;
```

The `gpu` feature runs Sanity through CubeCL/wgpu; the output goes into
`from_sanity_output` unchanged:

```rust
use cubecl::wgpu::WgpuDevice;
use bonsai_rs::sanity_sc_rs::gpu::sanity_gpu;

let client = cubecl::Device::from(WgpuDevice::default()).client();
let post = sanity_gpu::<f32>(&counts, &cell_totals, None, &client)?;
let lik = from_sanity_output(&post, None)?;
```

### Every gene, not the HVGs

Both of the ingest's gene filters, the S5 conditioning check and the
signal-to-noise cut, depend on one gene's posteriors alone. `sanity_gene_passes`
decides them per gene, so it drops straight into Sanity's select variants and
only the genes that would reach the tree are ever stored:

```rust
use bonsai_rs::sanity_sc_rs::sanity_select;

let ingest = IngestParams::default();
let post = sanity_select::<f32, _>(&counts, &cell_totals, None, |g| {
    sanity_gene_passes(g.log_fold_changes, g.error_bars, g.variance, &ingest)
})?;
```

`sanity_gpu_select` takes the same predicate on the GPU. Sanity shares nothing
across genes but the cell totals, so the counts can also be fed in chunks of
genes and the survivors concatenated: the same result, with memory bounded by a
chunk. On 10,000 cells with all 16,974 genes as candidates that kept 2,751, in
2.7 s on an M1 Max GPU against 55 s on its ten CPU cores (2026-10-13).

It reads Sanity's log fold changes, not the log transcription quotients: S5
inverts a zero-mean prior. On 64 simulated cells by 300 genes, fold changes give
back the generating tree exactly (Robinson-Foulds 0, recovery 0.950); quotients
give 100 of 122 and 0.016.

## Python

```bash
uv pip install bonsai-rs
```

```python
import bonsai_rs as bs

res = bs.bonsai_from_counts(counts, verbose=1)  # cells x genes, dense or scipy sparse
xy = bs.layout(res.tree)

tree = bs.anndata.bonsai(adata, layer="counts")  # needs bonsai-rs[anndata]
tree.nodes  # pandas, one row per node, cell names on the leaves
```

`verbose` is `0`, `1` or `2`, as `Quiet`, `Normal` and `Detailed` above. It
prints from Rust to the process's stdout, so in a notebook it lands in the
kernel's terminal, not the cell. It covers both Sanity and the tree search.

Docs at [bixverse.github.io/bonsai-rs](https://bixverse.github.io/bonsai-rs/).
Bindings live in `python/` and version separately.

## Performance

Counts to tree on simulated Baron pancreas counts (SI section E: 17,499 genes,
seed 31). Rust Sanity in `f32`, then `bonsai_prepared::<f32>` at the defaults,
scored against the tree that generated the counts. bonsai-rs 0.5.0, Apple M1
Max, one run each, 2026-12-04:

| cells | genes kept | Sanity s | tree s | Robinson-Foulds | distance recovery |
|---|---|---|---|---|---|
| 512 | 2,321 | 4.7 | 1.9 | 139 | 0.744 |
| 5,000 | 2,683 | 28 | 26 | 1,296 | 0.670 |
| 10,000 | 2,751 | 57 | 68 | 2,593 | 0.466 |
| 25,000 | 2,846 | 137 | 165 | 6,145 | 0.504 |

Counts, true trees and results are in the
[`bench-data-v1`](https://github.com/bixverse/bonsai-rs/releases/tag/bench-data-v1)
release; `reference/comparison/run_release.sh` reruns the lot
([how](reference/comparison/README.md#the-readme-benchmark-data-release)).

### Against the published implementation

A dated record, not rerun. bonsai-rs 0.3.0, 2026-10-13, against the published
implementation on the same simulator's counts run through the original Sanity
binary. Those Sanity outputs are gone, so the gene sets differ from the table
above and the rows don't compare across tables. Same input, same scorer:

| cells | genes | | seconds | Robinson-Foulds | distance recovery |
|---|---|---|---|---|---|
| 512 | 2,382 | bonsai-rs | 2.4 | 136 | 0.652 |
| 512 | 2,382 | published | 386 | 146 | 0.633 |
| 5,000 | 2,701 | bonsai-rs | 32 | 1,304 | 0.543 |
| 5,000 | 2,701 | published | 4,868 | 1,937 | 0.496 |
| 5,000 | 2,701 | published, backbone 2,048 | 2,514 | 1,899 | 0.578 |
| 5,000 | 2,701 | published, backbone 1,000 | 1,794 | 1,959 | 0.569 |
| 10,000 | 2,767 | bonsai-rs | 83 | 2,575 | 0.539 |
| 10,000 | 2,767 | published | 16,062 | 5,149 | 0.281 |
| 10,000 | 2,767 | published, backbone 2,048 | 3,529 | 3,946 | 0.368 |
| 10,000 | 2,767 | published, backbone 1,000 | 3,594 | 4,191 | 0.347 |

The published backbone mode is its fast route for large data: built on a
subset of 2,048 or 1,000 cells, the rest placed onto it. bonsai-rs is 40 to 80
times faster than that at 5,000 and 10,000 cells, 150 and 190 times faster than
the published standard run, and 600 to 2,600 splits closer to the true tree.
Distance recovery is ahead at 10,000. At 5,000 this run landed in the poorer of
two basins and the backbone edges it, 0.578 against 0.543. At 512 it's a tie.
Results differ with the order SPR visits subtrees in. Timings aren't like for
like (ten threads against one process). [Comparison](docs/COMPARISON.md) has
the caveats and the loglikelihoods.

### Exact or approximate search

The default search is **approximate**. SPR and NNI (steps 5 and 6) are most of
the run. As the paper specifies them, every sweep revisits every subtree and
every edge. The default skips that:

- **SPR** re-proposes only subtrees within five edges of what the last sweep
  changed, and after an acceptance re-applies the rest of its chunk instead of
  proposing it again.
- **NNI** caches each edge's gain and rescores only near the last move. Same
  finished tree as exact on all thirteen datasets measured.

Full search on the benchmark data above, tree seconds only, 0.5.0, 2026-12-04:

| cells | exact | approximate | loglikelihood, exact / approximate | Robinson-Foulds | recovery |
|---|---|---|---|---|---|
| 512 | 4.1 s | 1.9 s | -476,379 / -476,391 | 137 / 139 | 0.745 / 0.744 |
| 5,000 | 89 s | 26 s | -5,445,634 / -5,444,829 | 1,306 / 1,296 | 0.547 / 0.670 |
| 10,000 | 443 s | 68 s | -11,088,882 / -11,089,125 | 2,642 / 2,593 | 0.407 / 0.466 |
| 25,000 | 3,321 s | 165 s | -28,629,632 / -28,630,752 | 6,080 / 6,145 | 0.541 / 0.504 |

One run each. Exact isn't uniformly better: at 5,000 the approximate run found
the higher likelihood. SPR's subtree order alone moves results by more than
these gaps ([performance](docs/PERFORMANCE.md#how-much-one-real-data-run-says)).

Want the search exactly as the paper specifies it? It's one setting away:

```rust
use bonsai_rs::prelude::*;

let mut params = BonsaiParams::default();
params.spr.search = SprSearch::Exact;
params.nni.search = NniSearch::Exact;
let out = bonsai::<f32>(&means, &sds, n_cells, n_genes, None, Some(params), Verbosity::Quiet)?;
```

In Python: `bs.bonsai(..., search="exact")`.

The default also starts from a Ward linkage rather than the paper's greedy merge
(SPEC 9.1). The greedy merge chains on real data, and the results are worse and
3 to 5x slower. `StartTree::GreedyMerge` (Python `start="greedy"`) brings it
back for like-for-like reproduction.

[Performance](docs/PERFORMANCE.md) has the numbers and the failures,
[design](docs/DESIGN.md) the build.

## Licence

MIT. See `LICENSE`.

The reference implementation is CC-BY-NC-4.0. A port would be Adapted Material
under section 1(a) and couldn't be MIT. So this crate is built only from the
paper and its CC-BY-4.0 Supplementary Information, via [specs](docs/SPEC.md).
[Provenance](PROVENANCE.md) has the full position; contributors, read it first.

## Citing

Cite the paper. This is an independent implementation and claims none of the
science.

---

<p align="center">
  <a href="https://github.com/bixverse">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/bixverse/.github/main/profile/assets/bixverse-dark.png">
      <img alt="Part of bixverse" src="https://raw.githubusercontent.com/bixverse/.github/main/profile/assets/bixverse-light.png" width="240">
    </picture>
  </a>
</p>
