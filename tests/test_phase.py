import numpy as np
import pytest

from keen.equilibria import interior_equilibrium
from keen.model import debt_rate, keen_rhs
from keen.params import BASE
from keen.phase import continue_in_compact_coordinates, zero_level_curves
from keen.solvers.wrappers import simulate_keen


def test_debt_rate_matches_rhs() -> None:
    rng = np.random.default_rng(3)
    for omega, lam, d in rng.uniform([0.5, 0.5, -1.0], [1.2, 0.99, 5.0], size=(20, 3)):
        assert debt_rate(omega, d, BASE) == pytest.approx(keen_rhs(0.0, np.array([omega, lam, d]), BASE)[2], rel=1e-12)


def test_zero_level_curves_of_a_circle() -> None:
    x = np.linspace(-2.0, 2.0, 401)
    grid_x, grid_y = np.meshgrid(x, x)
    curves = zero_level_curves(x, x, grid_x**2 + grid_y**2 - 1.0)
    assert len(curves) == 1
    np.testing.assert_allclose(np.hypot(curves[0][:, 0], curves[0][:, 1]), 1.0, atol=1e-4)


def test_debt_nullcline_passes_through_equilibrium() -> None:
    eq = interior_equilibrium(BASE)
    assert debt_rate(eq.omega, eq.d, BASE) == pytest.approx(0.0, abs=1e-12)


def test_crisis_continuation_reaches_bad_equilibrium() -> None:
    first = simulate_keen((0.75, 0.70, 0.1), 300.0, BASE)
    second = continue_in_compact_coordinates(first.y[:, -1], first.t[-1], 300.0, BASE)
    assert second.status == 0
    assert second.y[2, 0] == pytest.approx(0.01)
    assert np.all(second.y[:, -1] < 1e-3)
    assert np.all(second.y[:, -1] > 0.0)
