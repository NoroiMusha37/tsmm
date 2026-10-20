# src/keen/

## Purpose

The `keen` Python package: model, analysis, solvers, continuation, control.

## Ownership

- `schemas.py` — pydantic DTOs; `KeenParams` is frozen, validated, changed only via `replace(...)`
- `params.py` — `BASE`, the Grasselli & Costa Lima (2012) base parameter set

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
