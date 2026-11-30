# scripts/

## Purpose

One script per figure or table; `run_all.py` at the root runs every `scripts/*.py` in name order.

## Ownership

- `tab01_parameters.py` — base parameters and similarity numbers as `\kn...` macros
- `fig01_goodwin_portrait.py` — F1 Goodwin vector field, nullclines, first-integral levels, orbit period
- `fig02_goodwin_series.py` — F2 Goodwin time series
- `fig03_keen_stable.py` — F3 convergent Keen path (series + 3D), early cycle period, settling time, max debt
- `fig04_keen_crisis.py` — F4 crisis anatomy with continuation in u = 1/d
- `fig05_nullclines.py` — F5 nullclines in the (ω, d) projection and 3D
- `fig06_separatrix.py` — F6 saddle cycle, stable manifold, d₀* bisection (≈ 2 min)
- `fig07_stiffness.py` — work–precision of DOPRI5/Radau/BDF/LSODA and Jacobian eigenvalues along the crisis path, LSODA's minimum share of model time in Adams mode (≈ 80 s)
- `fig08_bifurcation.py` — F8 continuation, Hopf, cycle branch, brute-force regimes (≈ 2.5 min)
- `fig10_feedback.py` — F10 feedback rule: κ₂ = 85 shock experiments and base-κ₂ rescue, k_crit, subsidy size
- `fig11_optimal_control.py` — F11 PMP debt relief: sweep + BVP, J*, no-policy cost, path values, Hamiltonian grid check, inactive control bounds (fails otherwise), random perturbations, post-T convergence (≈ 40 s)
- `fig12_sensitivity.py` — F12 log-sensitivities of J* and total relief for r, κ₂, α, ν, c, a_d, ρ, T (≈ 3 min)
- `fig13_calibration.py` — F13 US calibration 1960–2019: data vs calibrated E₁, stability, κ₂*, κ₂ stability threshold and bound on κ₂*/κ₂ at fixed π̄, cycle period, outcome from the last observed state; writes `results/calibration.json`; Ukrainian data diagnostics
- `tab03_hopf.py` — κ₂*, E₁ at κ₂*, ω₀, transversality, l₁, shock table ±Re q (≈ 1 min)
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
