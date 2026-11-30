# src/keen/

## Purpose

The `keen` Python package: model, analysis, solvers, continuation, control.

## Ownership

- `schemas.py` — pydantic DTOs; `KeenParams` is frozen, validated, changed only via `replace(...)`
- `params.py` — `BASE`, the Grasselli & Costa Lima (2012) base parameter set
- `schemas.py` also holds `DimensionlessParams` (8 similarity numbers, built with `from_params`)
- `model.py` — `debt_rate(ω, d)` (ḋ does not depend on λ), Phillips curve, investment function (exponent capped at `EXP_CAP`), Goodwin, Keen, dimensionless Keen and compactified (u = 1/d, extended to u = 0) right-hand sides, Goodwin first integral; functions accept floats and arrays (the compact RHS is scalar only)
- `derivatives.py` — Φ and κ derivatives of any order, analytic Goodwin/Keen Jacobians (pass as `jac=` to Radau/BDF), central-difference `numerical_jacobian`
- `equilibria.py` — Goodwin centre, interior equilibrium E₁ (closed form, `InteriorEquilibrium` DTO), boundary roots of F(d) by sign scan + brentq
- `stability.py` — K₀, K₁, K₂ (`LinearizationCoefficients`), characteristic coefficients, Routh–Hurwitz, eigenvalues at E₁/boundary/bad equilibrium, Goodwin frequency, `oscillatory_eigenvector` (unit norm, largest component real positive) and `oscillatory_shock_direction` = Re q/|Re q|; `hopf_kappa2` (closed form), `hopf_transversality` (analytic), `recalibrated_stability_threshold` and `hopf_margin_bound` (κ₂ dependence of the calibration at fixed π̄), generic Kuznetsov `first_lyapunov_coefficient`, `keen_first_lyapunov_coefficient`
- `solvers/dopri5.py` — own Dormand–Prince 5(4): `dopri5_step`, `dense_output`, adaptive `dopri5` (PI control, events via brentq on the dense output, t_eval, backward time, `is_valid` step rejection)
- `solvers/wrappers.py` — `integrate` (own DOPRI5 or SciPy with the same `IntegrationResult`), events `debt_threshold` (d > 100) and `employment_guard` (1 − λ < 1e-6, i.e. wage explosion), generic `simulate` (both events are crises; `crisis_time` returns the first) and `simulate_keen`
- `solvers/schemas.py` — `Event` protocol, `IntegrationResult`
- `control/feedback.py` — subsidy rule g = −k(λ − λ̄): RHS, analytic Jacobian, closed-loop coefficients, `critical_gain` (positive root of the Routh–Hurwitz quadratic, 0 when K₂ ≤ 0), `approximate_critical_gain` = rK₂/K₁, `simulate_feedback`
- `control/schemas.py` — `OptimalControlProblem` (baseline T = 50, ρ = 0.03, a_d = 0.1, c = 10, s_T = 1, j_max = 0.3, x₀ = (0.9, 0.9, 3.0); optional fixed `target` (λ̄, d̄), default E₁ of `params`), `OptimalSolution` (state in (ω, λ, d)), `Sensitivity`
- `control/optimal.py` — debt-relief PMP in y = (ln ω, logit λ, d): vectorized RHS, analytic Jacobian, costate equation, clipped j*, `forward_backward_sweep` (LSODA, relaxation 0.2), `solve_pmp_bvp` (`solve_bvp` from a sweep guess; direct guesses fail), `solve_optimal_control` (both, optional warm start), cost by forward quadrature, extremality checks, `log_sensitivities` (targets fixed at baseline, warm sweep tol 1e-4 + BVP)
- `plotting.py` — Agg backend, shared style, `new_figure`, `save_figure` (pdf + png into `figures/`)
- `derivatives.py` also holds `keen_second_derivatives`/`keen_third_derivatives` (Appendix A.3 tensors, checked against SymPy)
- `phase.py` — crisis continuation in u = 1/d (`continue_in_compact_coordinates`), zero-level curves via contourpy for nullclines
- `phase.py` also: Poincaré map on λ = λ̄ (upward), `find_periodic_orbit` (Newton; `poincare_jacobian` = monodromy projected along the flow onto the section), `monodromy`, Floquet multipliers, `stable_manifold` (backward integration), `classify`, `basin_boundary_debt` (bisection)
- `continuation.py` — generic `pseudo_arclength`, E₁ branch in κ₂, Hopf location (a₁a₂ − a₃ sign change + brentq), saddle-cycle branch (secant predictor)
- `bifurcation.py` — `local_extrema`, `amplitude_growth`, `brute_force_diagram` (`DiagramSample.regime`: decaying/growing/sustained/crisis)
- `calibration.py` — readers for `data/` (PWT subset, BIS, FRED), `us_series` (`AnnualSeries`), `window_averages` (`MacroAverages`), `fitted_profit_share` (relative least squares of E₁'s ω, d on the window means), `calibrate` (GCL κ₀, κ₂ kept, κ₁ from κ(π̄) = νγ, Φ(0) = −0.04 and λ̄ = mean λ), `dominant_period` (detrended periodogram), `ukraine_diagnostics`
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
