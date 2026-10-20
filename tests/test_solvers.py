import math

import numpy as np
import pytest
from scipy.integrate._ivp.rk import RK45

from keen.model import goodwin_first_integral, goodwin_rhs
from keen.params import BASE
from keen.solvers.dopri5 import A, B, C, E, P, dense_output, dopri5, dopri5_step
from keen.solvers.wrappers import check_keen_domain, integrate, make_event, simulate_keen


def exp_sin(t: float, y: np.ndarray) -> np.ndarray:
    return y * math.cos(t)


def oscillator(t: float, y: np.ndarray) -> np.ndarray:
    return np.array([y[1], -y[0]])


def test_tableau_matches_reference() -> None:
    np.testing.assert_allclose(A.sum(axis=1), C, atol=1e-15)
    assert B.sum() == pytest.approx(1.0, abs=1e-15)
    np.testing.assert_allclose(A, RK45.A[:, :5], atol=1e-15)
    np.testing.assert_allclose(B, RK45.B, atol=1e-15)
    np.testing.assert_allclose(C, RK45.C, atol=1e-15)
    np.testing.assert_allclose(E, -RK45.E, atol=1e-15)
    np.testing.assert_allclose(P, RK45.P, atol=1e-15)


def fixed_step_error(n: int) -> float:
    t, y, h = 0.0, np.array([1.0]), 2.0 / n
    for _ in range(n):
        y, _, _ = dopri5_step(exp_sin, t, y, h, exp_sin(t, y))
        t += h
    return abs(y[0] - math.exp(math.sin(2.0)))


def test_convergence_order_is_five() -> None:
    errors = [fixed_step_error(n) for n in (10, 20, 40)]
    orders = [math.log2(errors[i] / errors[i + 1]) for i in range(2)]
    assert all(4.7 < q < 5.3 for q in orders)


def test_dense_output_matches_step_end() -> None:
    y, h = np.array([1.0]), 0.3
    y_new, k, _ = dopri5_step(exp_sin, 0.0, y, h, exp_sin(0.0, y))
    np.testing.assert_allclose(dense_output(y, h, k, 1.0), y_new, rtol=1e-14)
    middle = dense_output(y, h, k, 0.5)
    assert abs(middle[0] - math.exp(math.sin(0.15))) < 1e-6


def test_adaptive_accuracy_and_t_eval() -> None:
    t_eval = np.linspace(0.0, 10.0, 11)
    result = dopri5(oscillator, (0.0, 10.0), [1.0, 0.0], rtol=1e-10, atol=1e-12, t_eval=t_eval)
    assert result.status == 0
    np.testing.assert_allclose(result.t, t_eval)
    np.testing.assert_allclose(result.y[0], np.cos(t_eval), atol=1e-8)


def test_backward_integration() -> None:
    result = dopri5(lambda t, y: y, (1.0, 0.0), [math.e], rtol=1e-10, atol=1e-12)
    assert result.t[-1] == 0.0
    assert result.y[0, -1] == pytest.approx(1.0, rel=1e-9)


def test_terminal_event_with_direction() -> None:
    falling = make_event(lambda t, y: y[0] - 0.5, terminal=True, direction=-1.0)
    rising = make_event(lambda t, y: y[0] - 0.5, direction=1.0)
    result = dopri5(lambda t, y: -y, (0.0, 5.0), [1.0], rtol=1e-10, atol=1e-12, events=(falling, rising))
    assert result.status == 1
    assert result.t_events[0][0] == pytest.approx(math.log(2.0), abs=1e-10)
    assert result.t_events[1].size == 0
    assert result.t[-1] == pytest.approx(math.log(2.0), abs=1e-10)
    assert result.y[0, -1] == pytest.approx(0.5, abs=1e-10)


def test_event_at_initial_point_is_ignored() -> None:
    event = make_event(lambda t, y: y[0] - 1.0, terminal=True)
    result = dopri5(lambda t, y: -y, (0.0, 1.0), [1.0], events=(event,))
    assert result.status == 0


def test_non_finite_initial_rhs_raises() -> None:
    with pytest.raises(FloatingPointError):
        dopri5(lambda t, y: np.full_like(y, np.nan), (0.0, 1.0), [0.0])


def test_goodwin_first_integral_with_own_solver() -> None:
    result = dopri5(goodwin_rhs, (0.0, 200.0), [0.8, 0.9], args=(BASE,), rtol=1e-12, atol=1e-14)
    v = goodwin_first_integral(result.y[0], result.y[1], BASE)
    assert np.max(np.abs(v - v[0])) / abs(v[0]) < 1e-8


@pytest.mark.parametrize("method", ["DOPRI5", "LSODA", "Radau"])
def test_crisis_time(method: str) -> None:
    result = simulate_keen([0.75, 0.70, 0.1], 300.0, BASE, method=method, rtol=1e-8, atol=1e-10)
    assert result.status == 1
    assert result.t_events[0][0] == pytest.approx(91.3, abs=0.5)


def test_stable_trajectory() -> None:
    result = simulate_keen([0.75, 0.75, 0.1], 300.0, BASE, method="DOPRI5", rtol=1e-8, atol=1e-10)
    assert result.status == 0
    assert result.y[2].max() == pytest.approx(2.00, abs=0.01)


def test_wrapper_returns_uniform_result() -> None:
    result = integrate(oscillator, (0.0, 1.0), [1.0, 0.0], method="LSODA", rtol=1e-10, atol=1e-12)
    assert result.success and result.y.shape == (2, result.t.size)
    assert result.t_events == [] and result.nrejected is None


def test_domain_check() -> None:
    check_keen_domain(np.array([[0.5], [0.5], [1.0]]))
    for bad in ([[0.0], [0.5], [1.0]], [[0.5], [1.0], [1.0]]):
        with pytest.raises(ValueError):
            check_keen_domain(np.array(bad))
