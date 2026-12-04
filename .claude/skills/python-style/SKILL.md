---
name: python-style
description: Python coding rules for bonsai-rs, covering the thin PyO3 wrapper and package in python/ (Sanity, the Bonsai tree build, tree utilities and AnnData glue over a Rust core). Use this skill whenever writing, editing, or reviewing Python code, including .py files or any code blocks tagged as Python. Covers beartype runtime validation, numpy at the boundary, pandas only where AnnData speaks it, match statements, type annotations, the astral toolchain (uv, ruff, ty), and a strong preference for functional/procedural code over heavy OOP. Apply these rules even when the user does not explicitly mention style.
---

# Python style (bonsai-rs)

## Hard rules
- Toolchain: `uv` for env and deps, `ruff` for lint and format, `ty` for type checking. No `pip`, no `poetry`, no `black`, no `isort`, no `mypy` unless a project predates this choice.
- Type annotations on every function signature, including private ones. Use PEP 604 unions (`str | int`, `list[str] | None`), not `Union` or `Optional`.
- `@beartype` on every function for runtime type validation. Yes, including private helpers.
- This package takes and returns `numpy` arrays (dense or `scipy.sparse` counts through the `sparse` extra, `AnnData` through the `anndata` extra). `pandas` appears only in the AnnData glue (`_anndata.py`), where names and node tables go back as `pd.Index` / `pd.DataFrame` because that is what AnnData holds. Nowhere else. `polars` applies only if tabular output appears outside AnnData.
- Array and string checks happen once, at the FFI boundary (`_validate.py`). `pandera` is not used here.
- `pathlib.Path` over `os.path`. Use `Path(p).suffix` not `os.path.splitext`.
- British English in docstrings and comments: `normalise`, `serialise`, `behaviour`.
- Keyword-only arguments via `*` for anything optional or boolean-ish.
- No numerics in Python. Anything heavier than validation and array coercion goes to the Rust core.

## Functional and procedural by default
Python is not Java. Prefer plain functions and modules over classes. A class earns its place only when at least one of the following is true:

1. **It carries state that multiple methods need.** Nothing in this package does: the entry points (`sanity`, `bonsai`, `bonsai_from_counts`) and the tree utilities in `tree.py` are functions.
2. **It crosses a serialisation boundary.** Anything validated and deserialised from YAML/JSON.
3. **It is a structured record with behaviour.** Config objects with computed properties derived from stored fields.
4. **The framework demands it.** pytest fixtures.

If none of those apply, write a function. A `DataProcessor` class with a single `process()` method is a function with extra steps. A `ValidatorFactory` is almost always wrong.

### Structured records
For data containers:

- **`@dataclass(frozen=True, eq=False)`** for result records (`Tree`, `BonsaiResult` and the rest of `_types.py`, `AnnDataBonsai`). Light, stdlib, no runtime cost beyond a normal class.

`pydantic` is not a dependency of this package. Do not add it; use a `dataclass` or a plain dict payload.

### Inheritance
- One level is fine. Two is suspicious. Three means you are writing Java.
- Mixins are acceptable for cross-cutting concerns.
- Prefer composition over inheritance.

### Refactoring smell-tests
If you see one of these, push back:

- A class hierarchy where the leaves are all near-identical except for one string. Use a single class with that string as a field.
- `*Manager`, `*Handler`, `*Coordinator`, `*Helper`, `*Service` classes that wrap one function. Just use the function.
- `__init__` that only assigns arguments to `self` with no validation or derived state, paired with one or two methods. This is a closure pretending to be a class. Write a function.
- `@staticmethod` on more than one method of a class. The class is a namespace, not an object. Use a module instead.

## Polars
Only if tabular output appears. Lazy by default, one `.method()` per line in long chains, materialise late. No polars in the numeric path.

## Beartype
- Decorator goes immediately above the function, below any other decorator that depends on the wrapped signature.
- Beartype catches the wrong type. `_validate.py` catches the wrong shape or dtype before the call reaches Rust.
- Do not silence beartype with `Any`. If you genuinely cannot type something, write a comment explaining why.

## Dispatch and control flow
- `match`/`case` for any dispatch with three or more branches, especially over string tags:

```python
match layer:
    case None:
        x, var_names = adata.X, adata.var_names
    case str() if layer in adata.layers:
        x, var_names = adata.layers[layer], adata.var_names
    case "raw" if adata.raw is not None:
        x, var_names = adata.raw.X, adata.raw.var_names
    case _:
        raise ValueError(f"No layers[{layer!r}].")
```

- Always have a `case _:` arm that raises a descriptive error.

## Error handling
- Bad input raises `ValueError` or `TypeError` at the boundary with a message naming the argument. A custom exception class only if callers need to catch it separately.
- Catch narrow types. `except OSError as e: raise ValueError(...) from e` is fine; bare `except:` is not.
- Never swallow exceptions silently. If you intend to ignore one, log it and explain why in a comment.

## Docstrings
Google-style (`Args:`, `Returns:`, `Raises:`), as the package already does; mkdocstrings renders it. Example:

```python
def check_pair(
    means: np.ndarray, sds: np.ndarray, *, names: tuple[str, str] = ("means", "sds")
) -> tuple[np.ndarray, np.ndarray]:
    """Coerce a means/SD pair into what the core borrows.

    Args:
        means: ``(n_cells, n_features)``.
        sds: Same shape.
        names: Argument names for error messages.

    Returns:
        The two arrays, same dtype, C-contiguous.

    Raises:
        TypeError: If either does not hold numbers.
        ValueError: If either is not 2-D or is empty, or the shapes differ.
    """
```

Every public function gets one. Internal helpers get a one-line summary minimum.

## Imports
- Top of file, three groups separated by blank lines: stdlib, third-party, first-party. Ruff handles ordering automatically with `ruff format`.
- Prefer explicit imports over `from x import *`.
- Module-level constants are upper case and sit at the top of the module under a `# Globals` box (see `_validate.py`).

## Logging
- Standard `logging` module for libraries.
- Never `print()` in library code. `print` is for scripts and notebooks.

## Project layout
- maturin layout: `python/bonsai_rs/` holds the package, `python/src/` the PyO3 crate (lib `_bonsai_rs`), `python/pyproject.toml` and `python/Cargo.toml` sit next to them. `src/` at the repo root is the Rust core, not Python. Keep `_bonsai_rs.pyi` in step with `python/src/`.
- Tests in `python/tests/`, run with `pytest`.
- Docs in `python/docs/`, built with mkdocs and mkdocstrings, which reads the installed package: `maturin develop --release` first.
- `pyproject.toml` declares dependencies and ruff config (`ty` runs on defaults). No `setup.py`, no `requirements.txt`.
- Pin via `uv lock`. Commit the lockfile.

## Things to refuse to write
- `import pandas` outside `_anndata.py`
- Numerics in Python (they go to the Rust core)
- `from typing import Optional, Union, List, Dict` (use built-ins and `|`)
- `pip install ...` in instructions (use `uv add` or `uv pip install`)
- Functions without type annotations
- Untyped `**kwargs` that swallow arbitrary keys
- `os.path.join` / `os.path.splitext` when `Path` is available
- Bare `except:` or `except Exception:` without re-raise
- `print()` in library code
- A class that exists only to hold one method (write the function)
- `*Factory`, `*Manager`, `*Service`, `*Helper` classes unless the framework actually demands it
- Multi-level inheritance hierarchies (more than one level deep) for plain data
- American spellings
