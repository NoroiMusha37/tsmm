import numpy as np
import pytest
import sympy as sp
from scipy.integrate import solve_ivp

from keen.model import goodwin_first_integral, goodwin_rhs, investment, keen_rhs, keen_rhs_compact
from keen.params import BASE


def test_goodwin_first_integral_is_conserved_symbolically() -> None:
    omega, lam = sp.symbols("omega lambda", positive=True)
    alpha, beta, delta, nu, phi0, phi1 = sp.symbols("alpha beta delta nu phi0 phi1", positive=True)
    gamma = alpha + beta + delta
    omega_bar = 1 - nu * gamma
    phillips = phi1 / (1 - lam) ** 2 - phi0
    v = (omega - omega_bar * sp.log(omega)) / nu + phi1 * (sp.log(lam / (1 - lam)) + 1 / (1 - lam)) - (
        phi0 + alpha
    ) * sp.log(lam)
    omega_dot = omega * (phillips - alpha)
    lam_dot = lam * ((1 - omega) / nu - gamma)
    assert sp.simplify(sp.diff(v, omega) * omega_dot + sp.diff(v, lam) * lam_dot) == 0


def test_goodwin_first_integral_drift() -> None:
    sol = solve_ivp(
        goodwin_rhs, (0.0, 200.0), [0.8, 0.9], method="DOP853", rtol=1e-12, atol=1e-14, dense_output=True, args=(BASE,)
    )
    assert sol.success
    omega, lam = sol.sol(np.linspace(0.0, 200.0, 4001))
    v = goodwin_first_integral(omega, lam, BASE)
    assert np.max(np.abs(v - v[0])) / abs(v[0]) < 1e-8


def test_goodwin_first_integral_minimum_at_centre() -> None:
    omega_bar = 1.0 - BASE.nu * BASE.gamma
    lam_bar = 1.0 - np.sqrt(BASE.phi1 / (BASE.alpha + BASE.phi0))
    omega, lam = np.meshgrid(np.linspace(0.6, 1.1, 101), np.linspace(0.9, 0.995, 101))
    v = goodwin_first_integral(omega, lam, BASE)
    assert v.min() >= goodwin_first_integral(omega_bar, lam_bar, BASE)


def test_crisis_trajectory_stays_in_domain() -> None:
    def debt_explodes(t: float, y: np.ndarray, p: object) -> float:
        return y[2] - 100.0

    debt_explodes.terminal = True
    sol = solve_ivp(
        keen_rhs, (0.0, 300.0), [0.75, 0.70, 0.1], method="LSODA", rtol=1e-10, atol=1e-12, events=debt_explodes, args=(BASE,)
    )
    assert sol.status == 1
    assert sol.t_events[0][0] == pytest.approx(91.3, abs=0.5)
    omega, lam, _ = sol.y
    assert np.all(omega > 0.0)
    assert np.all((lam > 0.0) & (lam < 1.0))


def test_compact_system_matches_original() -> None:
    rng = np.random.default_rng(1)
    for omega, lam, d in rng.uniform([0.1, 0.1, 0.5], [1.5, 0.99, 50.0], size=(50, 3)):
        f = keen_rhs(0.0, np.array([omega, lam, d]), BASE)
        g = keen_rhs_compact(0.0, np.array([omega, lam, 1.0 / d]), BASE)
        np.testing.assert_allclose(g, [f[0], f[1], -f[2] / d**2], rtol=1e-10, atol=1e-14)


def test_compact_system_extends_to_infinite_debt() -> None:
    z = np.array([0.5, 0.5, 0.0])
    g = keen_rhs_compact(0.0, z, BASE)
    assert g[2] == 0.0
    assert g[1] == pytest.approx(0.5 * (BASE.kappa0 / BASE.nu - BASE.gamma))
    for u in [1e-2, 1e-3, 1e-4]:
        slope = (investment(1.0 - 0.5 - BASE.r / u, BASE) - BASE.kappa0) / u
        assert abs(slope) < 1e-10
