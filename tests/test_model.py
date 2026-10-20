import numpy as np
import pytest
from scipy.integrate import solve_ivp

from keen.model import investment, keen_rhs, keen_rhs_dimensionless, phillips
from keen.params import BASE
from keen.schemas import DimensionlessParams

DIMLESS = DimensionlessParams.from_params(BASE)


def test_similarity_numbers() -> None:
    assert DIMLESS.phi1_bar == pytest.approx(BASE.nu * BASE.phi1)
    assert DIMLESS.c_bar == pytest.approx(0.1951923, abs=1e-7)
    assert DIMLESS.gamma_bar == pytest.approx(0.165)
    assert DIMLESS.r_bar == pytest.approx(0.09)
    assert DIMLESS.delta_bar == pytest.approx(0.03)


def test_investment_is_capped_without_overflow() -> None:
    with np.errstate(over="raise"):
        assert np.isfinite(investment(1e6, BASE))
    assert investment(-1e6, BASE) == pytest.approx(BASE.kappa0)


def test_functions_accept_arrays() -> None:
    lam = np.array([0.0, 0.96])
    np.testing.assert_allclose(phillips(lam, BASE), [-0.04, 0.0], atol=1e-15)
    pi = np.array([0.0, 0.1])
    np.testing.assert_allclose(investment(pi, BASE), BASE.kappa0 + BASE.kappa1 * np.exp(BASE.kappa2 * pi))


def test_rhs_rescaling_pointwise() -> None:
    rng = np.random.default_rng(0)
    for omega, lam, d in rng.uniform([0.5, 0.5, -1.0], [1.2, 0.99, 5.0], size=(50, 3)):
        f = keen_rhs(0.0, np.array([omega, lam, d]), BASE)
        g = keen_rhs_dimensionless(0.0, np.array([omega, lam, d / BASE.nu]), DIMLESS)
        np.testing.assert_allclose(g, [BASE.nu * f[0], BASE.nu * f[1], f[2]], rtol=1e-12, atol=1e-14)


def test_trajectories_agree_after_rescaling() -> None:
    t_end = 60.0
    t_eval = np.linspace(0.0, t_end, 121)
    y0 = np.array([0.75, 0.75, 0.1])
    tol = {"rtol": 1e-12, "atol": 1e-14}
    original = solve_ivp(keen_rhs, (0.0, t_end), y0, method="DOP853", t_eval=t_eval, args=(BASE,), **tol)
    z0 = np.array([y0[0], y0[1], y0[2] / BASE.nu])
    scaled = solve_ivp(
        keen_rhs_dimensionless,
        (0.0, t_end / BASE.nu),
        z0,
        method="DOP853",
        t_eval=t_eval / BASE.nu,
        args=(DIMLESS,),
        **tol,
    )
    assert original.success and scaled.success
    restored = scaled.y * np.array([[1.0], [1.0], [BASE.nu]])
    assert np.max(np.abs(restored - original.y)) < 1e-8
