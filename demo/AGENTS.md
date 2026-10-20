# demo/

## Purpose

The 2-minute live demo for the defense.

## Ownership

- `demo.py` — Matplotlib window: sliders for initial debt d₀ (start ω₀ = λ₀ = 0.9), investment sensitivity κ₂ and feedback gain k; time series and (ω, d) projection; title says crisis time or convergence

## Local Contracts

- Runs offline: `uv run python demo/demo.py`
- Each update must stay under 2 s (own DOPRI5, rtol 1e-6, T = 300 years); errors are shown in the window, never crash it
- `compute` and `describe` are the testable core; the GUI only draws

## Work Guidance

## Verification

- `uv run pytest -q tests/test_demo.py`

## Child DOX Index

None.
