# results/

## Purpose

Generated numbers used by the report and slides. Everything here is written by `scripts/` and committed.

## Ownership

- `numbers/<script>.tex` — macro fragment written by one script via `keen.results.write_numbers`
- `calibration.json` — calibrated parameters, window averages, stability summary and Ukrainian data diagnostics (written by `fig13_calibration.py`)
- `numbers.tex` — all fragments merged; the file the report and slides `\input`

## Local Contracts

- Never edit by hand; regenerate with `uv run python run_all.py`
- Macros are `\kn<Letters>`, values use the Ukrainian decimal comma (`0{,}165`) and must be used in math mode
- A macro name may be defined by only one fragment

## Work Guidance

## Verification

- `uv run python run_all.py` rebuilds without errors

## Child DOX Index

None.
