# Performance

Where the time goes, the rules we learnt, and a log of what worked and what
didn't. Timings on a ten-core M1 Max unless stated. Log dates are first commit;
this file started 2026-09-12, so rows dated then were measured on or before it.

## Now

`BonsaiParams::default()` in 0.5.0, `f32` storage, on SI section E counts
simulated from Baron's gene means and depths, through the Rust Sanity route
(`harness pipeline`), one run each, 2026-12-04. The inputs are the
`bench-data-v1` release:

| step | 5,000 by 2,683 | 10,000 by 2,751 | 25,000 by 2,846 | share at 25,000 |
|---|---|---|---|---|
| 1-2 linkage | 0.8 s | 3.0 s | 10.4 s | 6% |
| 3 polytomy | 0.03 s | 0.1 s | 0.3 s | 0% |
| 4 branch | 2.6 s | 7.4 s | 9.4 s | 6% |
| 5 SPR | 17.7 s | 43.6 s | 111.2 s | 67% |
| 6 NNI | 2.1 s | 6.9 s | 18.2 s | 11% |
| 7 branch | 1.9 s | 4.7 s | 10.5 s | 6% |
| 8 collapse | 0.5 s | 2.0 s | 5.1 s | 3% |
| total | 25.7 s | 67.8 s | 165.0 s | |

From 10,000 to 25,000 cells: total `n^0.97`, SPR `n^1.02`, NNI `n^1.06`,
linkage `n^1.34`, step 8 `n^1.01`. Two points over two gene panels, so a slope,
not a law. 0.4.0 on the same sets (2026-11-30) took 27.7 s, 64.5 s and
160.9 s; the library is unchanged apart from `ann-search-rs` 0.14, and one run
each doesn't separate the two.

Exact search on the same sets took 89.1 s, 442.8 s and 3,320.5 s. At 25,000
that is SPR 849 s and NNI 2,440 s: the exact NNI rescans every edge each round,
and it's the step that scales worst there.

Older numbers aren't directly comparable: 0.3.0 was timed in `f64` on the
earlier Sanity-preprocessed Baron sets (2026-10-13), 83.2 s at 10,000 and
181.8 s at 25,000. 0.1.1 took 203 s and 1,029 s on those sets, 0.2.0 72.4 s
and 208.3 s. On the
synthetic 65,536 by 1,000 set the full search took 215 s in 0.3.0, SPR 148 s
of it (226 s on 0.2.0).

- SPR is two thirds of the run, but close to linear: it runs on a live
  tree with stable ids and builds nothing to score a move
  ([design](DESIGN.md#search-topology)). About half its thread time is idle in
  small parallel regions; see [where SPR's time goes](#where-sprs-time-goes-2026-11-30).
- The steepest step is the linkage. NNI's three full edge scans were about
  14 s of its 20 s at 25,000 on 0.4.0, compute-bound at full thread use.
- The branch solves (4, 7 and 8) are a sixth of the run at 25,000 and a fifth
  at 10,000 since the prune and up sweep went level-parallel.

Counts to tree end to end is in [comparison](COMPARISON.md).

## Rules

1. **Measure a component's share before optimising it.** The share caps the
   return. `BlockedState` was 6x on a prune that's 2.4 per cent of a run.
2. **Check the pipeline calls it.** `BlockedState` was only built by a
   benchmark; the kNN restriction and ellipsoid bounds sat unwired for a week
   while the search ran cubic.
3. **Pick kernels by call count, not looks.** `edge_newton` runs 35 to 45 times
   per pair and earned SIMD; `split_derivative` looks hot, runs 0.07 times, and
   measured flat.
4. **Measure exponents at the shipped parameters.** At 200 features polytomy and
   NNI went `n^2.83` and `n^2.60`; at 2,000, `n^1.08` and `n^0.97`.
5. **Expect the first diagnosis to be wrong.** Four for four on SPR and NNI; see
   [Diagnoses that were wrong](#diagnoses-that-were-wrong).
6. **Ablate at more than one noise level.** At low noise SPR costs 20x and
   changes nothing; at noise 1.6 it wins 27.5 of 4,090 splits and is 7.3x
   *faster* than skipping it.
7. **Justifications expire.** "X is fine because Y is small" needs rechecking
   when Y's denominator moves. The linkage made prune-based steps most of the
   run; the prune itself was still 2.8 per cent, but that had to be re-measured.
8. **Smaller isn't cheaper.** Collapsing zero-length edges before step 5 drops
   an eighth of the nodes and makes SPR 30 per cent slower: regrafts land next
   to bigger stars.
9. **A generator isn't the data.** Ward tied on synthetic and wins on real.
   Splice pairs cost 5 to 11 nats synthetic, 437 to 737 real.
10. **Sweep sizes, not just shapes.** Revisit radius 3 held on every shape and
    at 5,000 cells, then broke at 10,000.
11. **Watch core utilisation.** After the linkage change the pipeline got 1.26x
    from ten cores, invisible until a `RAYON_NUM_THREADS=1` run.
12. **Time on an idle machine, alternating against a kept baseline.** On
    2026-09-24 load wandered 2 to 27 and the same step 6 measured 98 s and
    156 s. Quality survives load; timings don't.
13. **One real-data run is one draw.** Equally valid searches spread about
    1,000 nats at both 5,000 and 10,000; see
    [How much one real-data run says](#how-much-one-real-data-run-says). Trust an
    approximation that reproduces the exact tree; treat a few hundred nats as
    noise unless it repeats across sizes.

## Log

### What worked

| recorded | change | effect |
|---|---|---|
| 2026-08-28 | Adaptive ellipsoid sizing on redraw-versus-walk cost | 0.109 s against 0.170 and 0.175 for fixed schedules either side |
| 2026-09-05 | Lazy SPR proposal rows | 93.19 s to 6.71 s at 2048 by 200; `n^1.98` to `n^1.47` |
| 2026-09-06 | Wire in the kNN restriction and ellipsoid bounds | 1478.8 s to 37.4 s at 512 by 2000; `n^2.9` to `n^1.8` |
| 2026-09-12 | Structural NNI filter over the star result | 1.98 s to 0.75 s at 2048 by 200; per round `n^1.53` to `n^1.02` |
| 2026-09-12 | Ward linkage start replacing search step 2 | 66.08 s to 17.06 s at 2048 by 2000; better on real data, see [Starting tree](#starting-tree) |
| 2026-09-12 | SPR proposals in parallel chunks, restarted on acceptance | 200.04 s to 24.44 s at 16384 by 2000; `n^1.45` to `n^1.31` |
| 2026-09-12 | SPR acceptance on the candidate's own terms, rows assembled not swept | 127.9 s to 19.1 s at 2048 by 2000, noise 1.6, with the above |
| 2026-09-12 | Graph linkage by mutual-nearest rounds instead of a chain | depth 131 to 12 at 4096 by 2000, 248 splits from the dense tree to 0 |
| 2026-09-12 | Edge solve started at `mean(d - s)`, stopped on the Newton correction | 22.4 to 4.6 passes per attachment |
| 2026-09-12 | Merge split by Illinois regula falsi instead of bisection | 58 to 20.5 derivative passes per pair |
| 2026-09-12 | Parallel edge solve in `optimise_branch_lengths` | 2.4x on ten cores, bit-identical |
| 2026-09-12 | Parallel edge scan in `nni_greedy` | 2.0x on top of the 3.8x it borrowed, bit-identical |
| 2026-09-12 | `f64x4` tier on `edge_newton` | 0.95 to 0.71 ns per feature; 14 per cent of the merge scan, 8 per cent of a run |
| 2026-09-13 | Scale-relative SPR acceptance floor | 2383.75 s to 616.26 s at 10,000 by 2,767, and a better tree |
| 2026-09-24 | SPR acceptance into a slot store instead of an `O(n p)` state copy | step 5 134.1 s to 101.4 s at 5,000 by 2,701, byte-identical tree |
| 2026-09-24 | SPR revisit radius 5, the default `SprSearch::Approximate` | steps 5 to 8 132.7 s to 84.8 s at 5,000 and 461.0 s to 257.8 s at 10,000, within a few nats everywhere; see [Revisit radius](#revisit-radius) |
| 2026-09-25 | Lazy NNI greedy phase, radius 5, the default `NniSearch::Approximate` | step 6 29.6 s to 5.9 s at 5,000 and 99.4 s to 16.5 s at 10,000, finished tree identical to the exact phase on all thirteen datasets; see [Lazy NNI](#lazy-nni) |
| 2026-09-25 | SPR arenas built by `Tree::from_level_ordered`, skipping the relabel `from_parents` does | step 5 42.3 s to 41.4 s at 5,000 and 125.3 s to 121.3 s at 10,000, byte-identical tree |
| 2026-09-27 | SPR scores moves on masked views with a fixed-point total, reruns a chunk's rechecks in parallel, reuses the accepted move's views | step 5 81.7 s to 56.0 s at 10,000, 256.3 s to 148.1 s at 25,000, 1,014.6 s to 320.1 s at 65,536; SPR 32k to 65k `n^1.94` to `n^1.59`; identical trees on eleven sets |
| 2026-09-27 | Prune and up sweep parallel over the nodes of a level | steps 4 and 7 3.4 to 4.1x on five sets (25.5 s to 7.3 s and 19.1 s to 5.9 s at 10,000), identical trees |
| 2026-09-27 | SPR on a live tree with stable ids, accepted moves applied to the changed paths only | step 5 384.0 s to 151.8 s at 65,536 and 1,244.5 s to 321.7 s at 131,072; SPR 65k to 131k `n^1.08`; identical trees |
| 2026-09-27 | NNI lazy phase on the live tree, with a gain index and per-round up rows | step 6 69.1 s to 41.2 s at 131,072, flat below 25,000 where the edge scans dominate; identical trees on twelve sets |
| 2026-11-17 | Linkage `merge_adjacency` rewrites neighbour lists in place instead of re-sorting each one per merge | `linkage_tree` 3.08 to 3.19 s to 1.61 to 1.72 s at 50,000 by 100 (cnv-sc-rs bins, ten threads), identical cell groups; the merge loop is serial and was most of the busy samples |
| 2026-11-30 | Polytomy scan resolves its stars in parallel batches, keeping the first merge in post-order | step 8 6.0 s to 3.2 s at 25,000 by 2,846 (`f32`, Rust Sanity route), identical trees at 5,000, 10,000 and 25,000; the scan was serial, main thread 83 per cent busy and workers 16 |

The big wins all stop materialising things: lazy rows form only what a proposal
reads, the NNI filter tests the star result instead of building a tree, the slot
store writes only changed rows. None made a kernel faster.

The parallel changes are bit-identical on purpose: the branch solve writes one
slot per node, the NNI scan breaks ties on the lower node id.
`test_the_greedy_phase_is_deterministic_whatever_the_thread_count` pins it at 1,
3 and 8 threads.

### What did not work

| recorded | attempt | why not |
|---|---|---|
| 2026-08-27 | `BlockedState`, feature-blocked parallel prune | 6x on a kernel that is 2.4 per cent of a run |
| 2026-09-12 | SIMD on `split_derivative` | runs 0.07 times per candidate pair; measured flat |
| 2026-09-12 | `edge_newton` with the division replaced by a multiply | 0.92 against 0.95 ns per feature, inside noise |
| 2026-09-12 | `edge_newton` with eight accumulator chains | 1.00 against 0.95, slower |
| 2026-09-12 | `edge_newton` with one division per four features | 1.23 against 0.95, much slower |
| 2026-09-12 | Ellipsoid sizing on walk depth | the walk is chunked, so every round reads shallow and the cap chose the answer |
| 2026-09-12 | Feature subsampling to rank merge candidates | argmax survives 4 of 15 checkpoints at a quarter of the features; see [Feature subsampling](#feature-subsampling) |
| 2026-09-12 | Chain or Boruvka agglomeration on the Bonsai merge gain | the score is not reducible; see [Reducibility](#reducibility) |
| 2026-09-12 | Tree-distance limit on SPR regrafts | the beam is `n^0.06`, so there is nothing to limit |
| 2026-09-12 | Warm-starting the beam's root find from the neighbour's optimum | 8.3 passes per solve against 5.8 from the mean start |
| 2026-09-12 | Counting sort in SPR's `assemble` | the height sort was never the cost; `Tree::from_parents` is |
| 2026-09-12 | Parallel pair scan on the four-member star inside the SPR proposal loop | 3.0 ms a resolution summed over threads against 0.7 sequential |
| 2026-09-12 | Redrawing the linkage graph more often to stop it chaining | the chain was the cause, not the cadence |
| 2026-09-13 | Collapsing zero-length internal edges before step 5 | 589 s against 451 in SPR, on an eighth fewer nodes |
| 2026-09-13 | Merging every mutually-best pair a round instead of the single best | step 2 seven to eight times faster, the tree no better; see [Starting tree](#starting-tree) |
| 2026-09-24 | Starting the SPR beam at the pruned subtree's origin only | 64 and 449 nats and 6 and 15 splits lost at 512; the 3 per cent of accepted moves that travel far carry real gain |
| 2026-09-24 | SPR revisit radius 3 | fine to 5,000 cells; at 10,000 step 6 inherits the work, 106 s to 273 s |
| 2026-09-24 | Scoring only the three splice pairs through the regrafted subtree | 437 and 737 nats and distance recovery 0.67 to 0.54 on real data, and slower; see [Splice pairs](#splice-pairs-through-the-regrafted-subtree) |
| 2026-09-25 | Expanding a beam start point's neighbours only when the start is within tolerance of the best | SPR 3 to 9 per cent faster, quality within 2 nats either way; too small to carry a knob |
| 2026-09-25 | SPR proposal chunk floor other than 8 | 2 to 6 flat, 10 to 32 slower (46.8 s to 70.4 s against 42.1 s at 5,000); the tree is identical at every floor, so the existing 8 stands |
| 2026-09-25 | Branch tolerance 1e-8 or 1e-7 on steps 4 and 7 instead of 1e-10 | saves 5 to 25 s; at 1e-8 landed in the worse basin at both 5,000 and 10,000, recovery 0.67 to 0.54 and 0.48 to 0.38; one draw each, see [How much one real-data run says](#how-much-one-real-data-run-says) |
| 2026-09-25 | Repeating a discarded SPR proposal from its previous target alone | step 5 43.3 s to 37.1 s at 5,000, 490 nats worse after step 5; one draw, inside the spread, so not proven harmful but not worth 14 per cent |
| 2026-09-27 | Writing rows element by element in the up and effective-leaf steps to skip zero-filling | slower; the loops stopped vectorising |
| 2026-11-30 | SPR lookahead: topping a small parallel region up with a prefix of the next chunk, scored on the same tree, dropped on acceptance | identical trees, SPR 20.8 s to 29.4 s at 5,000 and 47.2 s to 70.6 s at 10,000; a recheck costs about 2 ms and a fresh beam proposal 4.7 ms, so a recheck region waits on its slowest beam, and most lookahead is thrown away |
| 2026-11-30 | Scoring a beam node's neighbours in parallel, deciding in order | identical trees, SPR 18.2 s to 19.7 s at 5,000 and 41.4 s to 46.3 s at 10,000; nested fork-join on a busy pool |
| 2026-11-30 | `split_derivative` terms in blocks of 64, summed in order | identical bits, NNI 6.6 s to 7.2 s at 10,000; LLVM already vectorises the divisions (`fdiv.2d`) and keeps the reduction in order |
| 2026-11-30 | `RAYON_NUM_THREADS=8`, keeping the search off the two efficiency cores | 66.6 s against 66.1 s at 10,000, flat |
| 2026-11-30 | `VECLIB_MAXIMUM_THREADS=1` under the linkage's NN-descent GEMM | 9.7 s against 10.1 s at 25,000, inside noise, though Accelerate runs about 30 threads of its own beside rayon's ten |

## Notes

### Diagnoses that were wrong

- **SPR's `O(n p)` acceptance re-prune.** 0.03 per cent of the step: the split
  fingerprint discards 99.7 per cent of candidates first. The cost was
  *proposing*, five `O(n p)` sweeps per candidate to read a few dozen rows.
- **NNI's re-prune.** The cost was the filter, which built and walked a whole
  tree per candidate.
- **The placement beam behind SPR's `n^1.46`.** The beam is flat: 41 to 49 nodes
  over a sixteenfold growth in `n`.
- **SPR leaving work for NNI at 5k to 10k.** SPR was accepting rounding noise and
  cycling.
- **SPR's accept bookkeeping behind its `n^1.6`.** Timed 2026-09-26: 5 per cent
  of SPR at 25,000 cells. The cost was building three trees for every proposal
  that moved something (`O(n)` each, growing `n^1.96` from 8k to 32k) and
  re-proposing rechecked moves one at a time, 31 per cent of SPR's wall time.
  The accept path only mattered once those were gone.
- **The efficiency cores behind SPR's idle threads.** 2026-11-30: eight threads
  time the same as ten. The regions are simply too small.

The acceptance path did come back later. Once proposals were cheap, the
`O(n p)` state copy per accepted move was 23 of 42 s in SPR's first round at
5,000 cells (2026-09-24), all sequential with nine threads idle. The slot store
removed it.

### Where SPR's time goes, 2026-11-30

`f32`, 10,000 by 2,751 through the Rust Sanity route, timed per parallel region.
The first sweep proposes 19,997 subtrees and accepts 3,345, over about 3,850
regions; 2,450 of them hold fewer than eight proposals, mostly the rechecks
after an acceptance. Thread utilisation by region:

| region | proposals | utilisation |
|---|---|---|
| fresh, 8 to 15 | 7,952 | 63% |
| fresh, 64 to 255 | 3,821 | 91% |
| recheck, 1 | 737 | 10% |
| recheck, 2 to 7 | 5,701 | 20 to 36% |

About half of SPR's thread time is idle. The main thread is busy 4 per cent of
the time, so the serial accept path is not what blocks. Later sweeps are mostly
large fresh regions near full use. Of the busy time, `edge_newton_simd` takes 30
per cent, libm `log` 18 (mostly `edge_loglik` in the beam), `split_derivative`
15 and `up_step` 7. Two exact ways to fill the idle threads failed (see the
table). A cheaper exact proposal, or an approximation that pays for itself, is
what's left.

The `f32` path is the one to time: bixverse and the wheel run it. In `f64`,
step 8 was 20 s at 25,000 against 6 s in `f32`, because only the `f32` prune
has a SIMD tier.

### Revisit radius

After the first SPR sweep, only subtrees within `r` edges of a clade the last
sweep created are proposed again: TSP's don't-look bits. Before it, later rounds
cost two thirds of step 5 for a quarter of the moves.

Measured 2026-09-24 over thirteen datasets: balanced, random-branch and
unbalanced trees at noise 0.4, 1.0, 1.6 at 4,096 by 1,000, plus the four Sanity
configurations. `r = 5` is within a few nats of exact on all. `r = 3` too,
except at 10,000 cells, where step 6 inherits what step 5 skipped. Table in
`DEFAULT_REVISIT_RADIUS`, `src/search/spr.rs`.

### Lazy NNI

As specified, the greedy phase rescores every edge for each single interchange:
1.1 s a round at 5,000 cells and 2.2 s at 10,000, for 27 and 44 moves.
`NniSearch::Approximate` caches each edge's gain under its leaf set, rescores
only edges within five of the clades a move created, and rechecks the leading
cached gain before taking it (Minoux 1978 lazy greedy). When nothing cached
improves, a full scan runs, so it stops exactly where the exact phase does.

2026-09-25, same thirteen datasets, steps 5 to 8: identical finished tree on
all, to the last printed digit. On step 6 alone, radius 2 and 3 drifted 0.01 and
7.5 nats at 5,000; radius 5 was identical at both sizes. What's left is the
per-round settle, about 0.28 s at 10,000. Since 2026-09-27 the phase runs on
the live tree and forms up rows per round only where it rescores, which is what
took step 6 from 69 s to 41 s at 131,072 cells.

### How much one real-data run says

Not much. Runs differing only in SPR's subtree order are equally valid and
spread widely. 0.3.0 defaults, 2026-10-13:

| cells | SPR order | loglikelihood | Robinson-Foulds | recovery |
|---|---|---|---|---|
| 5,000 | longest branch, the default | -5,558,390 | 1,304 | 0.543 |
| 5,000 | random, seed 1 | -5,558,876 | 1,262 | 0.551 |
| 5,000 | random, seed 2 | -5,558,237 | 1,306 | 0.668 |
| 5,000 | random, seed 3 | -5,557,890 | 1,313 | 0.670 |
| 10,000 | longest branch, the default | -11,253,540 | 2,575 | 0.539 |
| 10,000 | random, seed 1 | -11,253,899 | 2,672 | 0.364 |
| 10,000 | random, seed 2 | -11,253,881 | 2,626 | 0.386 |
| 10,000 | random, seed 3 | -11,253,919 | 2,635 | 0.396 |
| 10,000 | random, seed 4 | -11,254,484 | 2,545 | 0.465 |
| 10,000 | random, seed 5 | -11,253,978 | 2,687 | 0.380 |
| 10,000 | random, seed 6 | -11,253,441 | 2,667 | 0.362 |
| 10,000 | random, seed 7 | -11,254,170 | 2,635 | 0.374 |
| 10,000 | random, seed 8 | -11,254,096 | 2,621 | 0.381 |

About 990 nats and recovery 0.54 to 0.67 at 5,000; 1,040 nats and 0.36 to 0.54
at 10,000. On 0.2.0 the same seeds spread 950 nats and 0.55 to 0.67, and 1,900
nats and 0.36 to 0.49; with `SprApprox::recheck` off they stayed inside that,
940 nats and 0.57 to 0.67, 1,700 nats and 0.37 to 0.49. A few
hundred nats on one run is noise. An approximation is only proven harmless when
it reproduces the exact result outright, as lazy NNI does. The revisit radius
does on the 512-cell and low-noise sets; at 5,000 and 10,000 it lands 3 nats
below and 467 above exact (2026-09-24), both inside the spread. Same caution the
other way: the loose branch tolerance's 1,281-nat, 0.38-recovery loss at 10,000
looks like a bad basin, not a measured cost.

**The loglikelihood doesn't pick the better tree.** At 5,000 it roughly does:
the best loglikelihood has the best recovery, the worst nearly the worst. At
10,000 it doesn't: seed 6 has the best loglikelihood and the worst recovery,
0.362; seed 4 the worst loglikelihood and the second best, 0.465. Best-of-several
by loglikelihood is cheap but buys likelihood, not recovery. The specified
longest-branch order isn't dominated: third loglikelihood of the four at 5,000,
second of nine at 10,000.

### Splice pairs through the regrafted subtree

A regraft onto an internal node leaves a four-member star, resolved by scoring
all six pairs. A pair and its complement give the same unrooted tree, so the
three pairs containing the regrafted subtree already cover every topology. Half
the splice for free? No. Against the radius-5 default, 2026-09-24:

| data | steps 5 to 8 | loglikelihood | Robinson-Foulds | recovery |
|---|---|---|---|---|
| 5,000 real, all six pairs | 84.8 s | -5,557,978 | 1,288 | 0.666 |
| 5,000 real, three pairs | 131.3 s | -5,558,415 | 1,310 | 0.545 |
| 10,000 real, all six pairs | 257.8 s | -11,252,721 | 2,624 | 0.476 |
| 10,000 real, three pairs | 566.0 s | -11,253,458 | 2,567 | 0.384 |

Worse branch lengths make SPR accept 5 to 20 per cent more, cheaper moves, and
NNI then runs two to four times longer. Step 7 doesn't repair the recovery loss:
the damage is in the topology.

### Feature subsampling

The merge gain sums over `p` features, so estimating on `p'` and rescaling looks
like a free 30x. Five checkpoints through a 128-member star at 2000 features,
three seeds, one shared column set per checkpoint:

| subsample | argmax agreed | mean relative error | mean nats lost |
|---|---|---|---|
| 32 | 1 / 15 | 9.4e-1 | 94.6 |
| 128 | 3 / 15 | 3.7e-1 | 26.1 |
| 512 | 4 / 15 | 1.2e-1 | 12.0 |

The estimator's SD is `p * sigma / sqrt(p')`, about 11 per cent of the gain at
`p' = 512`; competing merges differ by far less. A random *projection* is still
open, since it summarises every feature, but needs the precisions to be roughly
rank-1 in gene by cell. Unchecked.

### Reducibility

A merge changes the peeled remainder every other pair's score depends on, so it
can lift another pair above the merged pair's score. At 64 and 128 members: 10
to 32 inversions over 61 to 125 rounds, worst excess 3.6 to 13.2 nats, up to 60
per cent relative. Ward is reducible by construction, another reason to start
from it.

### Starting tree

`StartTree::Linkage` is the default; `StartTree::GreedyMerge` is SPEC 9.1. Use
the linkage for real work, the greedy merge to reproduce the paper.

2026-09-13, Sanity-preprocessed Baron, same genes, scored against the
generating tree:

| cells | start | Robinson-Foulds | distance recovery | loglikelihood | seconds |
|---|---|---|---|---|---|
| 512 | greedy | 175 | 0.600 | -527,518 | 19.9 |
| 512 | linkage | 147 | 0.591 | -527,499 | 4.8 |
| 512 s32 | greedy | 310 | 0.228 | -514,593 | 19.5 |
| 512 s32 | linkage | 220 | 0.318 | -513,567 | 6.2 |
| 5,000 | greedy | 1,368 | 0.518 | -5,560,648 | 723 |
| 5,000 | linkage | 1,293 | 0.666 | -5,557,975 | 169 |
| 10,000 | greedy | 3,305 | 0.260 | -11,270,741 | 3,680 |
| 10,000 | linkage | 2,632 | 0.466 | -11,253,188 | 630 |

Linkage wins loglikelihood and Robinson-Foulds at every size, recovery at three
of four, and is 3 to 5x faster. The exception, recovery at 512, flips on the
replicate.

The greedy criterion chains. Mean leaf depth after step 2:

| cells | greedy | linkage | log2(n) |
|---|---|---|---|
| 512 | 18.7 | 8.9 | 9.0 |
| 5,000 | 114.5 | 12.5 | 12.3 |
| 10,000 | 151.7 | 13.5 | 13.3 |

Steps 3 to 7 then spend their budget repairing it: at 10,000 the greedy start
leaves SPR 11,330 accepted moves over 32 rounds and NNI 457 over 458, against
4,755 and 47 from the linkage. A cluster's effective leaf carries `1/size` of
the noise, so at a few thousand features a big cluster sits closer to each
member than its own relatives do and swallows them one by one. Ward is biased
the other way: Lance-Williams distance grows with cluster size.

Rescheduling doesn't fix it. Merging every mutually-best pair per round made
step 2 7 to 8x faster with a *better* merge score and a worse tree:
Robinson-Foulds 175 to 186 at 512, 1,368 to 1,425 at 5,000, depth only down to
16.1 and 74.1. A big cluster still ends up every singleton's preferred partner;
those singletons are mutual with nothing, the round starves, and the chain
builds anyway.

### Earlier snapshots

2026-09-12, Ward start, 16384 synthetic leaves by 2000, before the slot store
and revisit radius: linkage 22 per cent, step 4 4, SPR 73, NNI 2. Exponents:
linkage 2.00, polytomy 0.98, branch 1.03, SPR 1.45, NNI 0.98, total 1.52.

At 512 by 2000, identical loglikelihoods throughout: exhaustive scan 1478.8 s,
kNN and ellipsoid bounds 37.4 s, lazy SPR and structural NNI 9.1 s.

## Reference

### Memory

**Dense `n x n` is dead above about 20k cells.** A Ward distance matrix is
2.1 GB at 16384 in `f64`, 4 TB at a million. A `k = 16` neighbour graph at a
million is 128 MB. That's why the linkage goes through `ann-search-rs`.

**`f32` accuracy depends on how far means sit from zero** (four leaves, 256
features):

| mean over separation | relative error in the difference |
|---|---|
| 0 | 1.1e-6 |
| 1e3 | 1.5e-6 |
| 1e5 | 3.2e-4 |
| 1e7 | 7.0e-2 |

Centred data is fine; uncentred at `1e7` isn't.

**`MergeScratch` is six `p`-length arrays per pair**, 48 KB at `p = 2000` in
`f32`. Over any sensible GPU shared-memory budget, so a cubecl merge kernel
would need to fuse `prepare` into the solve and recompute separations in
registers.

### The kernel in isolation

Pruning at 8192 cells by 2000 features:

| | time |
|---|---|
| numpy oracle, same equations | 468 ms |
| Rust, `f64` storage | 67 ms |
| Rust, `f32` storage | 40 ms |

Loglikelihoods match `reference/bonsai_ref.py` to twelve significant figures
(pruning only, not merge or branch solve). Measured while `NodeState::prune`
ran sequentially. Since 2026-09-27 it prunes the nodes of a level in parallel,
which took steps 4 and 7 down 3.4 to 4.1x on every search tree measured; the
table above has not been re-run, and a pure ladder, one node per level, is
unmeasured. Kernel only; [Now](#now) is the end-to-end number.

### Reproducing

```bash
cargo bench --bench pipeline     # end to end
cargo bench --bench steps        # per-step attribution
cargo bench --bench kernels      # single-threaded throughput per kernel
cargo bench --bench start_tree   # does step 2 earn its keep
cargo bench --bench merge_scan   # one round of candidate-pair scoring
```

[Now](#now) comes from `reference/comparison/run_release.sh` on the
`bench-data-v1` release.

Check `uptime` first. An implausible speedup means a sweep that did nothing.
