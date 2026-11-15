# slides/

## Purpose

The 10-minute Ukrainian Beamer deck.

## Ownership

- `slides.tex` — the deck: 12 frames (title, motivation, model, well-posedness, equilibria, Hopf, solvers, crisis path, saddle cycle, bifurcation diagram, control, calibration + conclusions)
- `latexmkrc` — selects XeLaTeX on Overleaf

## Local Contracts

- Same font and language setup as `report/`; 10–12 slides, ≤ 30 words each, one key result per slide
- Speaker notes are not kept here

## Work Guidance

## Verification

- `uv run pytest -q tests/test_report.py` (macros, figures); on macOS a local XeLaTeX build (see `CLAUDE.md`)

## Child DOX Index

None.
