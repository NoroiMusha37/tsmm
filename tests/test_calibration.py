import numpy as np
import pytest

from keen.calibration import calibrate, dominant_period, fitted_profit_share, ukraine_diagnostics, us_series, window_averages
from keen.equilibria import interior_equilibrium
from keen.model import investment, phillips
from keen.params import BASE
from keen.schemas import KeenParams
from keen.stability import hopf_kappa2, hopf_margin_bound, linearization_coefficients, recalibrated_stability_threshold

SERIES = us_series()
AVERAGES = window_averages(SERIES, 1960, 2019)
PARAMS = calibrate(AVERAGES)


def test_us_series_cover_the_window_without_gaps() -> None:
    assert SERIES.year[0] <= 1959 and SERIES.year[-1] >= 2019
    assert np.all(np.diff(SERIES.year) == 1)
    assert all(0.0 < x < 1.0 for x in SERIES.omega + SERIES.lam)


def test_window_averages_reject_uncovered_windows() -> None:
    with pytest.raises(ValueError):
        window_averages(SERIES, SERIES.year[0], 2019)


def test_calibrated_parameters_match_their_targets() -> None:
    eq = interior_equilibrium(PARAMS)
    assert eq.lam == pytest.approx(AVERAGES.lam, abs=1e-12)
    assert phillips(0.0, PARAMS) == pytest.approx(-0.04, abs=1e-12)
    assert investment(eq.pi, PARAMS) == pytest.approx(PARAMS.nu * PARAMS.gamma, rel=1e-12)
    assert (PARAMS.kappa0, PARAMS.kappa2) == (BASE.kappa0, BASE.kappa2)
    assert eq.pi == pytest.approx(fitted_profit_share(AVERAGES), abs=1e-12)


def test_fitted_profit_share_minimizes_relative_misfit() -> None:
    def misfit(pi: float) -> float:
        growth = AVERAGES.alpha + AVERAGES.beta
        d = (AVERAGES.nu * (growth + AVERAGES.delta) - pi) / growth
        omega = 1.0 - pi - AVERAGES.r * d
        return ((omega - AVERAGES.omega) / AVERAGES.omega) ** 2 + ((d - AVERAGES.d) / AVERAGES.d) ** 2

    best = fitted_profit_share(AVERAGES)
    assert misfit(best) < min(misfit(best - 1e-4), misfit(best + 1e-4))


def refit(kappa2: float) -> KeenParams:
    scale = PARAMS.nu * PARAMS.gamma - PARAMS.kappa0
    return PARAMS.replace(kappa2=kappa2, kappa1=scale * np.exp(-kappa2 * interior_equilibrium(PARAMS).pi))


def test_stability_of_the_refitted_equilibrium_depends_on_kappa2() -> None:
    threshold = recalibrated_stability_threshold(PARAMS)
    assert linearization_coefficients(refit(threshold)).k2 == pytest.approx(0.0, abs=1e-9)
    assert linearization_coefficients(refit(0.99 * threshold)).k2 > 0.0 > linearization_coefficients(refit(1.01 * threshold)).k2


def test_hopf_margin_stays_below_its_bound() -> None:
    bound = hopf_margin_bound(PARAMS)
    ratios = [hopf_kappa2(refit(k)) / k for k in (10.0, 20.0, 40.0, 1000.0)]
    assert ratios == sorted(ratios) and ratios[-1] < bound
    assert ratios[-1] == pytest.approx(bound, rel=1e-2)


def test_dominant_period_recovers_a_sine() -> None:
    t = np.arange(60.0)
    assert dominant_period(0.01 * t + np.sin(2.0 * np.pi * t / 10.0)) == pytest.approx(10.0)


def test_ukraine_data_diagnostics() -> None:
    diagnostics = ukraine_diagnostics()
    assert diagnostics.labour_share_constant_from <= 1995
    assert diagnostics.irr_lower_bound_years > 0
    assert diagnostics.output_change < 0.0 and diagnostics.employment_change < 0.0
