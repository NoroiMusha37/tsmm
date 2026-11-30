# tests/

## Purpose

pytest suite: reference values, invariants, solver accuracy, control checks.

## Ownership

- `test_params.py` — base parameter values, Phillips-curve anchors, `KeenParams` validation
- `test_cycles.py` — saddle cycle (§3), Poincaré fixed point, Poincaré Jacobian vs finite differences and multipliers, multipliers vs divergence, pseudo-arclength, E₁ branch + Hopf, extrema; slow: cycle branch, d₀*, regimes
- `test_demo.py` — demo scenarios (stable, crisis, rescue) run under 2 s
- `test_derivation.py` — SymPy derivation of Goodwin/Keen from the model identities and of the dimensionless form
- `test_model.py` — similarity numbers, overflow cap, array support, original vs dimensionless trajectories
- `test_feedback.py` — closed-loop polynomial (SymPy, numeric), Jacobian, k_crit = 0.000812 and its approximation, shock experiments at κ₂ = 85, base rescue with k = 0.2
- `test_optimal_control.py` — transformed RHS vs chain rule, Jacobian and costate vs finite differences, j* minimizes H, no-policy cost 16.649, fixed sensitivity targets; slow: PMP reference values and extremality
- `test_calibration.py` — data coverage, calibrated E₁ hits mean λ and κ(π̄) = νγ, Φ(0) = −0.04, least-squares optimality of π̄, κ₂ stability threshold and margin bound, Ukrainian diagnostics, periodogram on a sine
- `test_hopf.py` — derivative tensors vs SymPy, l₁ routine on the normal form, κ₂*, transversality, l₁ = 14.04, sign invariance, shock experiments (slow)
- `test_invariants.py` — Goodwin first integral (SymPy + drift), domain invariance on the crisis path (LSODA, crisis at t ≈ 91.3), compactified system
- `test_derivatives.py` — Φ/κ derivatives and analytic Jacobians vs finite differences
- `test_reference_values.py` — every equilibrium/stability row of the plan's acceptance table
- `test_solvers.py` — DOPRI5 tableau vs SciPy, order 5, dense output, events, backward time, Goodwin integral, crisis time for all methods
- `test_phase.py` — `debt_rate`, contour extraction, crisis continuation to the bad equilibrium
- `test_report.py` — every `\kn` macro used in report/slides is defined, every included figure exists, no control characters in LaTeX sources
- `test_results.py` — LaTeX number formatting and macro fragments

## Local Contracts

- `uv run pytest -q` runs fast tests only (`-m 'not slow'` in `pyproject.toml`) and must stay under 5 minutes
- Long tests are marked `@pytest.mark.slow` and run with `uv run pytest -q -m slow`
- Tolerances for reference values come from the plan's acceptance table; state them explicitly in each assert

## Work Guidance

## Verification

- `uv run pytest -q`

## Child DOX Index

None.
