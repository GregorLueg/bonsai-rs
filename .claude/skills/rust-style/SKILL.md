---
name: rust-style
description: Rust coding rules for bonsai-rs, tree representations of high-dimensional data under Brownian motion (likelihood kernels, branch-length optimisation, SPR/NNI tree search). Use this skill whenever writing, editing, or reviewing Rust code, including .rs files or any code blocks tagged as Rust. Covers error handling with thiserror, generic numeric traits, parallelism with Rayon, SIMD via the wide crate, cache-conscious data layouts, fused kernels, and documentation style. Apply these rules even when the user does not explicitly mention style.
---

# Rust style (bonsai-rs)

## Hard rules
- British English in documentation and comments: `normalise`, `centred`, `optimise`, `behaviour`.
- Every function, struct, enum and trait, public or private, has a doc comment with `### Params` and `### Returns` sections where they apply.
- Document fields in structures (even if private).
- Errors via `thiserror`. One crate-level enum, `BonsaiErrors` in `src/errors.rs`, sectioned by subsystem; add a variant to the matching section. No `Box<dyn Error>`, no `anyhow` in library code.
- Storage generic over `BonsaiFloat`; every reduction runs in `f64`. Do not hardcode `f32` or `f64` in storage if I do not ask explicitly for this when chasing performance.
- Numerical code is parallel by default via Rayon. Sequential is the exception, not the default.
- No `faer` here: the kernels are per-edge, per-feature reductions, not GEMM. Ask before adding a dependency.
- SIMD only where a measurement earns it, and `wide` types only in `src/utils/simd.rs`. More on SIMD later.
- No `unwrap()` in library code except where invariants are documented and locally obvious. `expect()` with a message is acceptable for "this cannot fail by construction" cases.

## Error handling
Single `thiserror`-derived enum per crate. Variants have struct fields (named, documented) rather than tuple variants when they carry context. Feature-gate variants belonging to optional features with `#[cfg(feature = "...")]`:

```rust
#[derive(Debug, Error)]
pub enum AnnSearchErrors {
    #[error("The query dimensions ({query_dim}) are not equal to the index dimensions ({index_dim}).")]
    DimensionMismatch {
        /// Dimension the index expects
        index_dim: usize,
        /// Provided query dimension
        query_dim: usize,
    },

    #[error("Distance metric '{0}' is not supported for this method.")]
    DistanceNotSupported(Dist),

    #[cfg(feature = "binary")]
    #[error("IO error: {0}")]
    IoError(#[from] std::io::Error),
}
```

Use `#[from]` for transparent conversions. Library functions return `Result<T, BonsaiErrors>`, not panics, for any condition the caller could reasonably hit. Panics are for broken invariants.

## Documentation
Every public or private function, struct, enum, and trait gets a doc comment. Format:

```rust
/// One-line summary.
///
/// Longer description if the behaviour is non-obvious. Mention algorithmic
/// properties (memory bounds, parallelism strategy, when the path is taken).
///
/// ### Params
///
/// * `data` - Description, including expected layout (row-major, flattened)
/// * `dim` - Description
///
/// ### Returns
///
/// Description of the returned value and its layout.
///
/// ### References
///
/// Author et al., Journal, Year (where relevant)
```

For structs use per-field `///` doc comments on the fields themselves. Internal helpers (`fn` not `pub`) also get documentations. Do not be lazy!

Every kernel cites the SI equation it implements, from `docs/SPEC.md`. Cite other papers where an algorithm comes from elsewhere. Never cite or paraphrase the reference implementation's code: see `PROVENANCE.md`.

## Parameter structs
Group related parameters into a `XxxParams` struct with `#[derive(Clone, Debug)]` (add `Copy` if all fields are `Copy`). Provide:

- `pub fn new(...) -> Self` documented constructor
- `impl Default for XxxParams` with sensible defaults
- An `Option<XxxParams>` parameter in the consuming function, resolved via `.unwrap_or_default()` or `.unwrap_or_else(...)` at the entry point

For optional fields where `None` means "auto-pick", resolve via a private `resolve_xxx` function with a documented heuristic. Keep the heuristic in one place.

## Performance patterns

### Cache locality
- Store matrices as flat `Vec<T>` in row-major order with explicit `dim` and `n`. Index with `&data[i * dim..(i + 1) * dim]`. If column-major order would benefit the algorithm, use that one. Basically use what is the best solution for the problem.
- Reorder data physically when it improves locality for the dominant access pattern (e.g. the tree arena: leaves first, internal nodes by height, so ascending index is a post-order and each level is contiguous). `NodeState` is row-major `[node][feature]`; keep it that way unless a measurement of the whole pipeline says otherwise.
- Use `chunks_exact(dim)` over manual indexing when iterating row-by-row.

### Parallelism
- Rayon `par_iter`, `par_chunks`, `par_chunks_mut` everywhere parallelism makes sense.
- Be wary of thread contention however. Consider which loops make sense to parallelise and which to execute sequentially.
- `for_each_init` with a thread-local scratch buffer to avoid per-iteration allocation.
- Determinism: same input, same tree, any thread count. Parallel reductions write per-unit contributions and sum them in a fixed order afterwards. Never `.sum()` or `reduce` over a `ParallelIterator` for a float total.
- Chunk size: `(n + num_threads - 1) / num_threads.max(1)`.
- Do not assume parallel is faster. Threshold constants (e.g. `EXHAUSTIVE_MAX_CELLS` in `tree/linkage.rs`) gate when each path activates; say in a `const` doc comment why the threshold exists (see Constants and tuning knobs).

### SIMD
- All `wide` code lives in `src/utils/simd.rs`; kernels call into it and stay generic. No intrinsics inline. If in doubt, ask.
- No SIMD tier without a measurement in its doc comment. Pick kernels by call count, not by how hot they look in isolation.
- Inline hot path helpers with `#[inline]` or `#[inline(always)]` where measured.

### Fused kernels
- When two operations share an inner loop, fuse them. Compute argmin and bounds in the same scan, not in two passes.
- Avoid materialising intermediates when the final result needs only a reduction. Trace tricks: `||K - KBA||_F^2 = ||K||^2 - 2 tr(K^2 B A) + tr(A A^T B^T K^2 B)`.
- Never materialise `K^2` if `K @ (K @ X)` works. Document this in the function comment.

### Sparse
- CSR with `data`, `indices`, `indptr` and a `shape: (usize, usize)`. Use `u32` for indices and `indptr` when the data fits.
- `transpose_and_convert` when an algorithm wants the other orientation. Cheap and idiomatic.
- Prune-and-renormalise for FW-style algorithms where tiny values explode memory; gate behind a `pruning` param.

## Constants and tuning knobs
Define performance thresholds as `const` at module top, each with a doc comment saying why it exists and what it trades off:

```rust
/// Cells up to which the exhaustive backend is used; NN-descent above it.
///
/// Conservative: NN-descent gives the identical tree at every size measured
/// (`backend` block of `benches/start_tree.rs`). kmknn is not chosen
/// automatically.
const EXHAUSTIVE_MAX_CELLS: usize = 4_096;
```

Do not bury magic numbers in function bodies.

Every threshold gives its source in the doc comment: an SI equation, or our own measurement with the date and the bench that produced it. Never carry over a constant tuned by the reference implementation. If a value is not tuned, say so plainly. Remember this crate works in `L`, not `2L`: halve any threshold taken from the paper.

## Sectioning
Section dividers as `//` boxes:

```rust
//////////////////////
// CentroidDistance //
//////////////////////

// or with hyphens for sub-sections

///////////
// Tests //
///////////
```

Module-level doc with `//!` at the top of each file describing what is inside and any non-obvious design choices. Keep it short and sweet however. Do not overword when not needed.

## Tests
Inline `#[cfg(test)] mod tests` at the bottom of each module. Use `approx` for floats: means on absolute error, loglikelihoods on relative. Test names describe the scenario: `test_single_feature_optimum`. Cover:

- Trivial inputs (single cluster, k=1)
- Edge cases (k larger than dataset, empty clusters)
- Reproducibility (same seed gives identical results)
- Path dispatch (forcing a specific code path via parameters)
- Numerical correctness against known values

## Things to refuse to write
- Storage hardcoded to `f32` or `f64` instead of generic `T: BonsaiFloat`. Reductions are the opposite: always `f64`, and keep the cancellation-safe forms (convex-combination means, the S33 pairwise identity) rather than "simplifying" them.
- `Box<dyn Error>` or `anyhow` in library code
- `wide` types or SIMD intrinsics outside `src/utils/simd.rs`
- `.sum()` on a `ParallelIterator`
- Materialising `K^2` (or any analogous intermediate) when `K @ (K @ X)` works
- Sequential loops over numerical work when parallel is the obvious choice
- Public items without doc comments
- Magic numbers in function bodies (use named `const`s)
- American spellings
