# Agent instructions

Read by Claude Code (via `CLAUDE.md`), Codex and other agents that honour
`AGENTS.md`. Humans are welcome too. One maintainer, Gregor, works on this
repo, and he often runs several agent sessions on it in parallel, so assume
another session may be changing things.

## Crate

`bonsai-rs`: tree representations of high-dimensional data under Brownian motion. Clean-room Rust implementation of Bonsai (de Groot, Morillo Leonardo, Pachkov, van Nimwegen, *Nature Biotechnology* 2026, doi 10.1038/s41587-026-03220-2). Library only. Input is a means matrix *and* a per-cell per-feature SD matrix; output is a tree, not coordinates. Python bindings in `python/`.

## Licence rules, binding

**Never open, clone, read or grep `dhdegroot/Bonsai-data-representation` or its Zenodo drop.** Not here, not in a sibling worktree, not through a subagent. It's CC-BY-NC-4.0; a port would be Adapted Material under section 1(a), incompatible with MIT.

Implementation reads [docs/SPEC.md](docs/SPEC.md) and nothing else. It's transcribed from the CC-BY-4.0 paper and SI, which are free to implement. Every kernel cites its SI equation.

Don't carry over their tuned constants. Every threshold is a named `const` whose doc comment gives its source: an SI equation, or our measurement with the date. [PROVENANCE.md](PROVENANCE.md) has the full position.

## Commands

```bash
cargo build --release
cargo test --release

# Single test
cargo test --release -- model::branch::tests::test_single_feature_optimum --exact --nocapture

# Benches: pipeline, steps, kernels, start_tree, merge_scan, prune_sweep, ...
cargo bench --bench steps

# numpy oracle for the pruning kernel
uv run --with numpy reference/bonsai_ref.py --leaves 8192 --features 2000

cargo doc --no-deps --open
```

The Python package in `python/` is its own cargo workspace root, so a root `cargo` command never compiles pyo3. It is versioned independently of the crate; changelog in `python/CHANGELOG.md`.

```bash
cd python
uv sync
uv run maturin develop --release
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run ty check
```

Release profile: `opt-level = 3`, `lto = "thin"`, `codegen-units = 4`.

## Layout

```
src/
  lib.rs          # crate policy header, #![warn(missing_docs)]
  errors.rs       # single BonsaiErrors enum, sectioned by subsystem
  bonsai.rs       # the pipeline: ingest, steps 1 to 8
  ingest.rs       # scale transform, feature selection, Sanity handover (SPEC 3)
  model/          # likelihood, branch, merge, place, global
  search/         # star, polytomy, spr, nni, candidates, bounds, live, masked
  tree/           # arena, linkage, newick, layout, distance, cluster, simulate
  utils/          # BonsaiFloat, scalar kernels, simd.rs (only file naming `wide`)
benches/          # plain `main`, harness = false
reference/        # numpy oracle, written from SPEC.md
python/           # PyO3 bindings, versioned separately
docs/             # SPEC (the only implementation source), DESIGN, PERFORMANCE, COMPARISON
```

## Invariants

**Arena.** Leaves are `0..n_leaves`, internal nodes follow ordered by height. So ascending index is a post-order, a parent row sits above its children (`split_at_mut`, no aliasing), and each level is contiguous. Violations break silently. `Tree::from_parents` relabels to enforce it.

**Live tree.** SPR and NNI's lazy phase run on `search::live::LiveTree`: stable ids, arena order kept per level, one conversion each way per step. Moves are scored on `search::masked` views without building a tree. New nodes are numbered by assembly (level order kept, height changers to the front or back, new nodes last), not by traversal; that is what lets an accept stay local. Debug builds check every proposal and accept against the built path, so run a debug harness on real data after touching either.

**One layout.** `NodeState`, row-major `[node][feature]`. A feature-blocked parallel `BlockedState` was 6x faster on the kernel, called "the production path" for a month, and only ever built by a benchmark. Prune was 2.1 to 2.4 per cent of a run then. Deleted 2026-09-06. Once SPR got cheap the sequential prune was three quarters of the global branch solve, and a level-parallel prune took steps 4 and 7 down 3.4 to 4.1x (2026-09-27). **Measure a component's share of the whole, and check the pipeline calls it, before optimising it.**

**Numerics.** Storage generic over `BonsaiFloat`, every reduction in `f64`. Don't "simplify" back:

- Effective means as a convex combination, `m_k + (m_l - m_k) * wd_l / w_a`, not `(wd_k*m_k + wd_l*m_l)/w_a`.
- The quadratic term via the pairwise identity (S33), never `sum wd*m^2 - w*m^2`.

Means are judged on absolute error, loglikelihoods on relative.

**Units.** Input divided by `sqrt(v_g)` at ingest; `2*pi` and `v_g` terms dropped. Loglikelihoods are up to a constant. **This crate works in `L`, not `2L`**: halve any threshold from the paper.

**Determinism.** Same input, same tree, any thread count. Parallel reductions sum per-unit contributions in a fixed order; SPR scores on fixed-point integer totals so a move's score doesn't depend on summation order. Never `.sum()` on a `ParallelIterator`.

## Conventions

- British English (`normalise`, `optimise`, `neighbours`, `centred`).
- `#![warn(missing_docs)]`; every item gets `### Params` / `### Returns`.
- One `thiserror` enum in `src/errors.rs`; add to the matching section. Caller-reachable failures return `Err`; panics are for broken invariants.
- `wide` types only in `src/utils/simd.rs`.
- Benches need `harness = false` in `Cargo.toml` and must check their output before reporting a timing. An implausible speedup means a sweep that did nothing.
- No SIMD tier without a measurement in its doc comment. Pick kernels by call count: `edge_newton` runs 35 to 45 times per pair and earned one; `split_derivative` looks hot, runs 0.07 times, measured flat.

## Style guides

Read the matching guide before writing or reviewing code:

- Rust: [.claude/skills/rust-style/SKILL.md](.claude/skills/rust-style/SKILL.md)
- Python: [.claude/skills/python-style/SKILL.md](.claude/skills/python-style/SKILL.md)

Heavy work goes to Rust. Python validates inputs, calls into Rust and hands back numpy arrays (or AnnData). No numerics in Python.

## How to write code here

### Decision ladder

Before writing anything, walk down this list and stop at the first yes:

1. Does this need to exist? No: skip it (YAGNI).
2. Does the stdlib do it? Use it.
3. Does a native platform feature do it? Use it.
4. Does an installed dependency (or the upstream crates `ann-search-rs` and `sanity-sc-rs`) do it? Use it.
5. Is it one line? Write one line.
6. Only then: the minimum that works.

### Rules

- KISS. No needless abstraction, no helpers that wrap one call, no being clever for its own sake.
- No Java. No trait or class hierarchies for their own sake, no `*Manager`, `*Factory`, `*Service`, no builder for a struct with three fields. Plain functions and flat data first; a trait earns its place when there are two real implementations.
- Write only the code the task asks for. No speculative options, scaffolding or tests nobody asked for. Doc comments are not optional, see the style guides.
- Validate inputs once, at the boundary. Do not check the same thing in both Python and Rust.
- Comments are rare: gotchas, invariants, non-obvious decisions. Never narrate the code, never leave tombstones for removed code. Delete dead code outright.
- If a docstring and the function body disagree, the body wins: fix the docstring.
- Do not guess APIs or signatures. Read the source, including the upstream crates `ann-search-rs` and `sanity-sc-rs` in `~/.cargo/registry`, or ask. If a file is truncated or the task is unclear, ask.
- `pub` Rust items and public Python names may be used by other packages. Ask before removing them.
- Do not touch `README.md`, `CHANGELOG.md` or `NEWS.md` unless asked. If a change alters behaviour, API or performance, say which docs are now out of date.
- Measure before claiming. Nothing is faster, fixed or working until a number or a passing test says so. Do not name a bottleneck before the stages are timed. Reference values from R or Python come from running them, never from memory.
- No emojis. No em dashes as punctuation.

## Working together

- One branch (or worktree) per task. Never push to `main`, never merge, never publish or bump versions unless asked. Gregor reviews and merges.
- Commit once the change builds and its tests pass. One-line messages, no body: `feat: ...`, `fix: ...`, `refactor: ...`, `docs: ...`, `test: ...`, `bench: ...`, `chore: ...`.
- Before planning, before each commit and before handing back, check `main` for drift (`git log --oneline HEAD..main`) and rebase if it moved. On conflicts, stop and ask.
- Benchmarks only count on a quiet machine. Announce a timing run to the other sessions on the machine, run nothing heavy during someone else's run, and mark numbers from an overlapping run as suspect.

## Elsewhere

[docs/SPEC.md](docs/SPEC.md) the algorithm, [docs/DESIGN.md](docs/DESIGN.md) the build, [docs/PERFORMANCE.md](docs/PERFORMANCE.md) what was optimised and what failed, [docs/COMPARISON.md](docs/COMPARISON.md) the black-box comparison and what may be said, [PROVENANCE.md](PROVENANCE.md) the licence position, [CHANGELOG.md](CHANGELOG.md) history.
