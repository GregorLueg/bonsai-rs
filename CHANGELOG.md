# Changelog

## 0.5.0

**Breaking**

- Needs `ann-search-rs` 0.14, which does not mix with earlier versions in one
  build. No change to the `bonsai-rs` API. The NN-Descent start tree (above
  4,096 cells) can differ at the same seed; on every simulated size measured
  it still matches the exact tree.

## 0.4.0

**Breaking**

- Removed `search::spr::spr_round`, `search::polytomy::centre_star` and
  `search::star::star_tree`, which had no callers. Use `spr`, and
  `star_tree_with(star, params, &mut AllPairs, verbosity)`.

**New**

- `ingest::sanity_gene_passes_as::<T>`: the `sanity_select` keep test at
  storage `T`, so it keeps exactly the genes a full Sanity run at `T` would.
  `sanity_gene_passes` is the `f64` case. With `f32` storage, the old `f64`
  test could drop a gene sitting on a threshold that the full run keeps.

**Performance**

- Step 8: the polytomy scan resolves its stars in parallel batches. Same trees
  at the same seed.

## 0.3.3

**Performance**

- Ward linkage start: `merge_adjacency` no longer re-sorts every neighbour's
  list on each merge.

## 0.3.2

**Dependencies**

- Version bump to `ann-search-rs` 0.13.0. Same trees at the same seed.

## 0.3.1

**Dependencies**

- Version bump to `ann-search-rs` 0.12.0.

## 0.3.0

**Breaking**

- cubecl 0.11 through the re-exported `sanity-sc-rs`: `sanity_gpu` and
  `sanity_gpu_select` lose their runtime generic and take cubecl's `&Client`.
  Build it with `cubecl::Device::from(WgpuDevice::default()).client()`, then
  `sanity_gpu::<f32>(&counts, &cell_totals, None, &client)`.

**Dependencies**

- `sanity-sc-rs` 0.4.0, `cubecl` 0.11.0, `ann-search-rs` 0.11.0 (faer 0.24).
- Above 4,096 cells the linkage start's NN-Descent graph now comes back exact,
  so trees at that size differ from 0.2.2. At 5,000 cells the difference sits
  inside the run-to-run spread of the search; see
  [comparison](docs/COMPARISON.md#counts-to-tree).
- The linkage start takes half the time: 5.9 s to 3.1 s at 10,000 cells, 26.1 s
  to 12.0 s at 25,000. The full search on Sanity-preprocessed Baron went from
  208 s to 182 s at 25,000, but 72 s to 83 s at 10,000, mostly SPR (46 s to
  54 s) on a different tree.
- The new 10,000-cell default tree has better recovery (0.409 to 0.539) and
  fewer clade fragments (26 to 22), but its long spike now mixes seven true
  clades and scores no better than the published tree on those cells. At
  5,000 the default landed in the poorer basin (recovery 0.666 to 0.543).
  [Comparison](docs/COMPARISON.md) and [performance](docs/PERFORMANCE.md) are
  rerun on 0.3.0.

## 0.2.2

**Features**

- Version bump of `sanity-sc-rs` to `"0.3.0"` with substantially improved
  speeds.

## 0.2.1

**Features**

- `ingest::sanity_gene_passes`: the ingest's two gene filters, the S5
  conditioning check and the `min_signal_to_noise` cut, decided per gene from
  Sanity's `f64` posteriors. Handed to `sanity_select` or `sanity_gpu_select`,
  only the genes that would reach the tree are stored, so every gene can go in
  with memory bounded by the survivors. In the prelude.
- `BonsaiParams::skip_posteriors` leaves `node_means` and `node_sds` empty,
  saving `2 * n_nodes * n_features` values. Off by default.
- `StepReport::seconds`: the wall time of each search step.
- `bonsai_rs::sanity_sc_rs` re-exports the Sanity crate under the `sanity`
  feature, so downstream code builds the `SanityOutput` that
  `from_sanity_output` takes.

**Dependencies**

- `sanity-sc-rs` 0.2.1, which adds `sanity_gpu_select`.
- `ann-search-rs` 0.9.

## 0.2.0

**Breaking**

- Backbone mode removed: `backbone`, `grow`, `BackboneParams`,
  `BackboneReport`, and `model::place::place_from`. With the Ward linkage start
  it saved about 3 per cent of a run and kept the whole-tree refinement that is
  the rest; measured on Baron 5k, 10k and 25k and two synthetic sets it was below
  the full search's loglikelihood on every dataset and seed and slower up to 25k.
  SPEC section 15 has the numbers.
- `equal_daylight` returns the `Layout` alone; `DaylightReport` is gone.
- `write_newick_labelled` is gone; `write_newick` never writes internal labels.
  The parser still reads and discards them.
- Removed as analytics or test-only: `EllipsoidBoundsParams`,
  `EllipsoidBoundsStats` and `EllipsoidBounds::{stats, nsteps}`
  (`EllipsoidBounds::new` takes the inner provider only), `BonsaiParams.bounds`,
  `NniRound` and `NniResult::trace`, `PolytomyResult::gain`,
  `SprResult::n_moves`, the `new` constructors of `SprApprox`, `NniApprox` and
  `PlacementParams` (build them as structs), `merge::gain_at`,
  `cluster_centres`, `summed_leaf_distance`, `Clustering::n_clusters`, the
  `objective` and `cuts` fields of `Clustering`, and `export::posteriors_csv`.
- The `DAYLIGHT_*` constants, `DEFAULT_LEAF_SPACING` and `has_edge_crossing`
  are private.

**Search**

- SPR and NNI's lazy phase run on a live tree with stable node ids. SPR scores a
  move on views of the pruned and regrafted trees, accepts on a fixed-point
  loglikelihood total, and applies an accepted move to the paths it changes
  only. SPR is close to linear in `n` up to 131,072 cells.
- NNI and polytomy resolution keep their rows across moves instead of settling
  the whole tree every round.
- Approximate SPR re-applies the rest of a chunk after an acceptance instead of
  proposing it again (`SprApprox::recheck`, on by default).
- The prune and the up sweep run the nodes of a level in parallel, which is
  most of the global branch solve (steps 4, 7 and 8).
- New nodes are numbered by assembly rather than traversal order, so trees
  differ from 0.1 within the run-to-run spread.

## 0.1.1

**Search**

- `SprSearch` and `NniSearch`: `Exact` is SPEC 9.3 and 9.4, `Approximate` is
  the new default. Approximate SPR re-proposes only subtrees within five edges
  of a clade the last sweep created; approximate NNI caches each edge's gain
  and rescores only near the last move (lazy greedy).
- SPR accepts a move into a slot store instead of copying the whole state, and
  builds its arenas already in level order (`Tree::from_level_ordered`).

**Ingest**

- `DEFAULT_MIN_SIGNAL_TO_NOISE` is 1, the paper's threshold, up from 0.25.
  Default runs select fewer genes and give different trees.
- `gpu` feature: Sanity through `sanity-sc-rs` 0.1.0 on CubeCL/wgpu; its output
  goes into `from_sanity_output` unchanged.

**Other**

- The comparison harness is published under `reference/comparison`.

## 0.1.0

First release. Clean-room, built from the paper and its CC-BY-4.0
Supplementary Information; see [provenance](PROVENANCE.md).

**Model**

- Ingest: the SPEC 3.1 scale transform, signal-to-noise feature selection,
  Sanity posteriors to likelihood parameters.
- `sanity` feature: `ingest::from_sanity_output` takes a `sanity-sc-rs` run
  straight to Bonsai input. Raw UMIs to tree without leaving Rust.
- Pruning recursion, row-major `[node][feature]`, parallel over features, so
  tree shape doesn't matter.
- Branch lengths by safeguarded Newton on the closed-form stationarity
  condition.
- Merge scoring with the two-stage split solve; node placement by beam search.

**Search**

- SPEC section 9's seven steps plus an eighth that collapses internal
  zero-length edges. [Design](docs/DESIGN.md) says why the order is fixed.
- kNN candidate restriction (SPEC 11) and ellipsoid upper bounds (SPEC 10).
  Without them it's cubic.
- Ward linkage start: same answer as the greedy merge, a fraction of the time.
- SPR with lazy proposal rows and a scale-relative acceptance floor; NNI
  generalised to polytomies with a structural move filter.
- Backbone mode (SPEC 15).

**Output**

- Newick in and out, equal-angle, equal-daylight and dendrogram layouts, path
  distances, posterior mean and SD for every node including ancestors.

**Numerics**

- Storage generic over `BonsaiFloat`, reductions in `f64`.
- Deterministic whatever the thread count.
- SIMD for `f32` storage and the branch solve, via `wide`.
