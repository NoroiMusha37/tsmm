# src/keen/

## Purpose

The `keen` Python package: model, analysis, solvers, continuation, control.

## Ownership

- `schemas.py` — pydantic DTOs; `KeenParams` is frozen, validated, changed only via `replace(...)`
- `params.py` — `BASE`, the Grasselli & Costa Lima (2012) base parameter set
- `schemas.py` also holds `DimensionlessParams` (8 similarity numbers, built with `from_params`)
- `model.py` — Phillips curve, investment function (exponent capped at `EXP_CAP`), Goodwin, Keen, dimensionless Keen and compactified (u = 1/d, extended to u = 0) right-hand sides, Goodwin first integral; functions accept floats and arrays (the compact RHS is scalar only)
- `results.py` — `tex_number` (Ukrainian decimal comma) and `write_numbers` (per-script macro fragments in `results/numbers/`, merged into `results/numbers.tex`, duplicates rejected)

## Local Contracts

- Parameters and tolerances are passed explicitly; no mutable module state
- `__init__.py` files stay empty; full-path imports (`from keen.params import BASE`)
- New DTOs go into the `schemas.py` of the module that owns them
- No comments; very short docstrings only on really complex functions and classes; English only

## Work Guidance

## Verification

- `uv run pytest -q`

## Child DOX Index

None.
