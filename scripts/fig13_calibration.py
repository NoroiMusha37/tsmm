import json
from pathlib import Path

import numpy as np

from keen.calibration import calibrate, dominant_period, fitted_profit_share, ukraine_diagnostics, us_series, window_averages
from keen.equilibria import interior_equilibrium
from keen.params import BASE
from keen.phase import classify
from keen.plotting import new_figure, save_figure
from keen.results import RESULTS_DIR, tex_number, write_numbers
from keen.solvers.wrappers import crisis_time, simulate_keen
from keen.stability import (
    hopf_kappa2,
    hopf_margin_bound,
    interior_eigenvalues,
    linearization_coefficients,
    recalibrated_stability_threshold,
)

WINDOW = (1960, 2019)
HORIZON = 60.0


def main() -> None:
    series = us_series()
    avg = window_averages(series, *WINDOW)
    params = calibrate(avg)
    eq = interior_equilibrium(params)
    eigenvalues = interior_eigenvalues(params)
    oscillatory = eigenvalues[np.argmax(np.abs(eigenvalues.imag))]
    year = np.array(series.year)
    inside = (year >= WINDOW[0]) & (year <= WINDOW[1])
    data_period = dominant_period(np.array(series.lam)[inside], longest=15.0)
    raw_state = np.array([series.omega[-1], series.lam[-1], series.d[-1]])
    shifted_state = raw_state + np.array([eq.omega - avg.omega, 0.0, 0.0])
    raw = simulate_keen(raw_state, HORIZON, params, method="DOPRI5", rtol=1e-10, atol=1e-12)
    shifted = simulate_keen(shifted_state, HORIZON, params, method="DOPRI5", rtol=1e-10, atol=1e-12)
    raw_crisis = crisis_time(raw)
    if raw_crisis is None or classify(shifted_state, params) != "equilibrium":
        raise RuntimeError("calibrated scenarios changed qualitatively; update the report text")
    ukraine = ukraine_diagnostics()

    fig, axes = new_figure(2, 2, width=7.6, height=5.2)
    panels = ((axes[0][0], series.omega, eq.omega, avg.omega, r"wage share $\omega$"),
              (axes[0][1], series.lam, eq.lam, avg.lam, r"employment rate $\lambda$"),
              (axes[1][0], series.d, eq.d, avg.d, r"corporate debt ratio $d$"))
    for ax, values, model, mean, label in panels:
        ax.plot(year, values, color="k", linewidth=1.0, label="US data")
        ax.axhline(model, color="C3", linestyle="dashed", label=r"calibrated $E_1$")
        ax.axhline(mean, color="C0", linestyle="dotted", label=f"mean {WINDOW[0]}–{WINDOW[1]}")
        ax.axvspan(*WINDOW, color="0.92", zorder=0)
        ax.set_ylabel(label)
        ax.set_xlabel("year")
    axes[0][0].legend(fontsize=7)
    ax = axes[1][1]
    ax.semilogy(raw.t + year[-1], raw.y[2], color="C3", label=f"observed {year[-1]} state")
    ax.semilogy(shifted.t + year[-1], shifted.y[2], color="C0", label=r"$\omega$ shifted by $\bar\omega - \langle\omega\rangle$")
    ax.axhline(eq.d, color="k", linewidth=0.6, linestyle="dotted")
    ax.set_xlabel("year")
    ax.set_ylabel(r"simulated $d$")
    ax.legend(fontsize=7)
    save_figure(fig, "fig13_calibration")

    summary = {
        "window": list(WINDOW),
        "averages": avg.model_dump(),
        "params": params.model_dump(),
        "profit_share": fitted_profit_share(avg),
        "equilibrium": eq.model_dump(),
        "k2": linearization_coefficients(params).k2,
        "eigenvalues": [[float(z.real), float(z.imag)] for z in eigenvalues],
        "hopf_kappa2": hopf_kappa2(params),
        "data_period": data_period,
        "last_year": int(year[-1]),
        "last_state": raw_state.tolist(),
        "raw_crisis_time": raw_crisis,
        "ukraine": ukraine.model_dump(),
    }
    Path(RESULTS_DIR / "calibration.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    write_numbers(
        "fig13_calibration",
        {
            "CalStart": str(WINDOW[0]),
            "CalEnd": str(WINDOW[1]),
            "CalAlpha": tex_number(avg.alpha, 3),
            "CalBeta": tex_number(avg.beta, 3),
            "CalDelta": tex_number(avg.delta, 3),
            "CalNu": tex_number(avg.nu, 3),
            "CalR": tex_number(avg.r, 3),
            "CalMeanOmega": tex_number(avg.omega, 3),
            "CalMeanLambda": tex_number(avg.lam, 3),
            "CalMeanDebt": tex_number(avg.d, 3),
            "CalPhiZero": tex_number(params.phi0, 4),
            "CalPhiOne": tex_number(params.phi1, 3),
            "CalKappaOne": tex_number(params.kappa1, 3),
            "CalPi": tex_number(eq.pi, 3),
            "CalEqOmega": tex_number(eq.omega, 3),
            "CalEqDebt": tex_number(eq.d, 3),
            "CalKTwo": tex_number(linearization_coefficients(params).k2, 3),
            "CalEigReal": tex_number(float(oscillatory.real), 3),
            "CalEigImag": tex_number(float(abs(oscillatory.imag)), 3),
            "CalEigLast": tex_number(float(eigenvalues[np.argmin(np.abs(eigenvalues.imag))].real), 3),
            "CalPeriod": tex_number(2.0 * np.pi / abs(oscillatory.imag), 3),
            "CalHalfLife": tex_number(np.log(2.0) / abs(oscillatory.real), 2),
            "CalHopf": tex_number(hopf_kappa2(params), 3),
            "CalHopfRatio": tex_number(hopf_kappa2(params) / params.kappa2, 2),
            "CalStabilityKappaTwo": tex_number(recalibrated_stability_threshold(params), 2),
            "CalHopfRatioBound": tex_number(hopf_margin_bound(params), 3),
            "BaseHopfRatioBound": tex_number(hopf_margin_bound(BASE), 3),
            "CalDebtForOmega": tex_number((avg.omega - 1.0 + params.nu * params.gamma) / (avg.alpha + avg.beta - avg.r), 2),
            "CalDataPeriod": tex_number(data_period, 2),
            "CalLastYear": str(year[-1]),
            "CalLastOmega": tex_number(raw_state[0], 3),
            "CalLastLambda": tex_number(raw_state[1], 3),
            "CalLastDebt": tex_number(raw_state[2], 3),
            "CalShiftedOmega": tex_number(shifted_state[0], 3),
            "CalRawCrisis": tex_number(raw_crisis, 2),
            "CalRawMaxOmega": tex_number(float(raw.y[0].max()), 2),
            "UaFirstYear": str(ukraine.first_year),
            "UaLastYear": str(ukraine.last_year),
            "UaLabourValues": str(ukraine.labour_share_values),
            "UaLabourConstantFrom": str(ukraine.labour_share_constant_from),
            "UaIrrLowerBound": str(ukraine.irr_lower_bound_years),
            "UaOutputChange": tex_number(100.0 * ukraine.output_change, 2),
            "UaEmploymentChange": tex_number(100.0 * ukraine.employment_change, 2),
            "UaCapitalChange": tex_number(100.0 * ukraine.capital_change, 2),
        },
    )


if __name__ == "__main__":
    main()
