# report/

## Purpose

The 15–20 page Ukrainian LaTeX report.

## Ownership

- `main.tex` — preamble and section order
- `sections/` — one file per report section, `00_abstract.tex` (Ukrainian + English), `appendix.tex`
- `refs.bib` — only sources actually opened
- `latexmkrc` — selects XeLaTeX on Overleaf

## Local Contracts

- XeLaTeX + polyglossia (Ukrainian) + CMU fonts; biblatex with biber
- Compiled by the students on Overleaf (manual upload of `report/`, `figures/` and `results/numbers.tex`); never claim a compile or page count you have not seen
- 11pt, 2 cm margins, bibliography in `\small`; the whole PDF (bibliography and appendices included) must stay within 20 pages; check with a local XeLaTeX build on macOS after every text change
- F12 (sensitivity bars) is not in the report: the sensitivity table carries the same numbers; F12 is kept for the slides
- Figures are found in `figures/` or `../figures/`; numbers come from `results/numbers.tex` macros, never typed by hand

- Cyrillic font families need `Ligatures=TeX` (else `--` prints literally); the English abstract switches the decimal comma to a point via `\mathcode`
- Reserved symbols: η = 1 − d/ν, s is the characteristic variable, A = νγ − κ₀, J₀ = J(E₁) at κ₂*, Ω₀ is the Hopf frequency, d_b are the roots of F, M(t) is the monodromy matrix, Φ is the Phillips curve, f̃ is the RHS in control coordinates
- Nouns next to count macros (years, iterations, nodes) agree with the current value; recheck them when `results/numbers.tex` changes

## Work Guidance

## Verification

- `uv run pytest -q tests/test_report.py` (macros defined, figures exist)

## Child DOX Index

None.
