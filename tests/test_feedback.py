import numpy as np
import pytest
import sympy as sp

from keen.control.feedback import (
    approximate_critical_gain,
    closed_loop_coefficients,
    critical_gain,
    feedback_jacobian,
    feedback_rhs,
    simulate_feedback,
)
from keen.derivatives import numerical_jacobian
from keen.equilibria import employment_equilibrium, interior_equilibrium
from keen.params import BASE
from keen.stability import oscillatory_shock_direction, routh_hurwitz_cubic

UNSTABLE = BASE.replace(kappa2=85.0)


def test_closed_loop_polynomial_symbolically() -> None:
    s, k, k0, k1, k2, r, sigma = sp.symbols("s k K0 K1 K2 r sigma")
    jacobian = sp.Matrix([[0, k0, 0], [-k1, -k1 * k, -r * k1], [k2, k2 * k, r * k2 - sigma]])
    expected = s**3 + (sigma - r * k2 + k1 * k) * s**2 + (k0 * k1 + sigma * k1 * k) * s + sigma * k0 * k1
    assert sp.expand((s * sp.eye(3) - jacobian).det() - expected) == 0


def test_closed_loop_coefficients_match_jacobian() -> None:
    gain = 0.01
    eq = np.array(interior_equilibrium(UNSTABLE).state)
    jacobian = feedback_jacobian(0.0, eq, UNSTABLE, gain, employment_equilibrium(UNSTABLE))
    np.testing.assert_allclose(np.poly(jacobian)[1:], closed_loop_coefficients(UNSTABLE, gain), rtol=1e-8)


def test_feedback_jacobian_matches_finite_differences() -> None:
    args = (UNSTABLE, 0.3, employment_equilibrium(UNSTABLE))
    y = np.array([0.85, 0.95, 2.0])
    numeric = numerical_jacobian(lambda v: feedback_rhs(0.0, v, *args), y, h=1e-7)
    np.testing.assert_allclose(feedback_jacobian(0.0, y, *args), numeric, rtol=1e-5, atol=1e-8)


def test_critical_gain_reference() -> None:
    gain = critical_gain(UNSTABLE)
    assert gain == pytest.approx(0.000812, abs=1e-5)
    assert not routh_hurwitz_cubic(*closed_loop_coefficients(UNSTABLE, 0.99 * gain))
    assert routh_hurwitz_cubic(*closed_loop_coefficients(UNSTABLE, 1.01 * gain))


def test_approximate_critical_gain() -> None:
    assert approximate_critical_gain(UNSTABLE) == pytest.approx(critical_gain(UNSTABLE), rel=2e-4)
    assert approximate_critical_gain(BASE) == critical_gain(BASE) == 0.0


@pytest.mark.parametrize("kappa2", [20.0, 60.0, 82.0, 100.0, 120.0])
def test_critical_gain_is_threshold(kappa2: float) -> None:
    p = BASE.replace(kappa2=kappa2)
    gain = critical_gain(p)
    assert routh_hurwitz_cubic(*closed_loop_coefficients(p, gain * 1.001 + 1e-12))
    if gain > 0.0:
        assert not routh_hurwitz_cubic(*closed_loop_coefficients(p, gain * 0.999))


def test_local_stabilization_is_not_enough() -> None:
    eq = np.array(interior_equilibrium(UNSTABLE).state)
    y0 = eq + 0.01 * oscillatory_shock_direction(UNSTABLE)
    gain = critical_gain(UNSTABLE)
    no_policy = simulate_feedback(y0, 1000.0, UNSTABLE, 0.0)
    weak = simulate_feedback(y0, 1000.0, UNSTABLE, 2.0 * gain)
    strong = simulate_feedback(y0, 1000.0, UNSTABLE, 10.0 * gain)
    assert no_policy.t_events[0][0] == pytest.approx(225.0, abs=2.0)
    assert weak.t_events[0][0] == pytest.approx(318.0, abs=3.0)
    assert strong.status == 0
    np.testing.assert_allclose(strong.y[:, -1], eq, atol=1e-5)


def test_feedback_rescues_base_crisis() -> None:
    result = simulate_feedback((0.75, 0.70, 0.1), 1000.0, BASE, 0.2)
    assert result.status == 0
    np.testing.assert_allclose(result.y[:, -1], interior_equilibrium(BASE).state, atol=1e-5)
