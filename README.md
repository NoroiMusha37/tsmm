# Keen debt-crisis model: analysis, simulation and control

Final research project for *Theory of Systems and Mathematical Modelling* (NaUKMA, specialty 113 "Applied
Mathematics"). We study **Keen's (1995) debt-crisis model**, built on **Goodwin's (1967) growth cycle**, in the
formulation of **Grasselli & Costa Lima (2012)**: well-posedness, equilibria and stability, the Andronov–Hopf
bifurcation and its first Lyapunov coefficient, numerical experiments (own integrator, continuation, separatrices,
Lyapunov spectrum), stabilizing policy (feedback rule and Pontryagin optimal control), and calibration on real data.

## The model

State: wage share ω, employment rate λ, private debt-to-output ratio d (years).

```
ω' = ω [Φ(λ) − α]
λ' = λ [κ(π)/ν − α − β − δ]
d' = κ(π)(1 − d/ν) − π + δ d,        π = 1 − ω − r d
Φ(λ) = φ₁/(1 − λ)² − φ₀,            κ(π) = κ₀ + κ₁ e^{κ₂ π}
```

Base parameters follow Grasselli & Costa Lima (2012): α = 0.025, β = 0.02, δ = 0.01, ν = 3, r = 0.03,
κ₀ = −0.0065, κ₁ = e⁻⁵, κ₂ = 20.

## Layout

```
src/keen/      the keen package (parameters, model, analysis, solvers, control)
tests/         pytest suite
scripts/       one script per figure/table
data/          observed US series for the calibration (sources in data/sources.md)
run_all.py     runs every script in scripts/ to regenerate results/ and figures/
results/       generated numbers (LaTeX macros)
figures/       generated figures (pdf + png)
demo/          live demo
report/        LaTeX report (Ukrainian)
slides/        Beamer slides (Ukrainian)
```

## Install and run

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```
uv sync                       # create the environment from uv.lock
uv run pytest -q              # fast tests
uv run pytest -q -m slow      # long tests
uv run python run_all.py      # regenerate results/ and figures/
uv run python demo/demo.py    # interactive demo
```

## Report

The LaTeX sources in `report/` and `slides/` compile with XeLaTeX (selected by `latexmkrc`), e.g. on Overleaf together
with `figures/` and `results/numbers.tex`.

## References

- M. R. Grasselli, B. Costa Lima (2012). *An analysis of the Keen model for credit expansion, asset price bubbles and
  financial fragility.* Mathematics and Financial Economics 6, 191–210.
- B. Costa Lima, M. R. Grasselli, X.-S. Wang, J. Wu (2014). *Destabilizing a stable crisis: employment persistence and
  government intervention in macroeconomics.* Structural Change and Economic Dynamics 30, 30–51.
- R. Albarrán-García, M. Alvarez-Ramírez, C. García-Azpeitia (2026). *Endogenous Cycles in a Keen–Goodwin Model with
  Minsky Debt.* arXiv:2603.29178.
- S. Keen (1995). *Finance and economic breakdown: modeling Minsky's "financial instability hypothesis".* Journal of
  Post Keynesian Economics 17(4).
- R. M. Goodwin (1967). *A growth cycle.*

