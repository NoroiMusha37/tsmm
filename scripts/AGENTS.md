# scripts/

## Purpose

One script per figure or table; `run_all.py` at the root runs every `scripts/*.py` in name order.

## Ownership

- `tab01_parameters.py` — base parameters and similarity numbers as `\kn...` macros
- `fig07_stiffness.py` — work–precision of DOPRI5/Radau/BDF/LSODA and Jacobian eigenvalues along the crisis path (≈ 80 s)
- `tab02_equilibria.py` — equilibria, K₀–K₂, characteristic coefficients, eigenvalues, periods

## Local Contracts

- Each script is runnable on its own (`uv run python scripts/<name>.py`) and from `run_all.py` (cwd = repo root)
- Figures go to `figures/` (pdf + png), numbers to `results/` (json/csv and `results/numbers.tex` macros)
- Figure labels use math symbols and English only; Ukrainian captions live in the LaTeX sources
- Deterministic: fixed seeds, explicit tolerances

## Work Guidance

## Verification

- `uv run python run_all.py`

## Child DOX Index

None.
