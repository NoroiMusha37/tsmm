import numpy as np
import pytest

from keen.control.optimal import (
    costate_rhs,
    from_transformed,
    hamiltonian,
    hamiltonian_minimizer_gap,
    optimal_control,
    perturbation_cost_changes,
    scaled_problem,
    solve_optimal_control,
    state_jacobian,
    state_rhs,
    targets,
    to_transformed,
    total_relief,
    uncontrolled_cost,
)
from keen.control.schemas import OptimalControlProblem
from keen.derivatives import numerical_jacobian
from keen.equilibria import interior_equilibrium
from keen.model import keen_rhs
from keen.params import BASE
from keen.phase import classify

PROBLEM = OptimalControlProblem(params=BASE)
X = np.array([0.85, 0.93, 1.7])
Y = to_transformed(X)
COSTATE = np.array([0.3, -0.7, 1.2])


def test_transform_round_trip() -> None:
    np.testing.assert_allclose(from_transformed(to_transformed(X)), X, rtol=1e-14)


def test_transformed_rhs_matches_chain_rule() -> None:
    omega, lam, _ = X
    f = keen_rhs(0.0, X, BASE)
    expected = np.array([f[0] / omega, f[1] / (lam * (1.0 - lam)), f[2] - 0.05])
    np.testing.assert_allclose(state_rhs(Y, 0.05, PROBLEM), expected, rtol=1e-12)


def test_state_jacobian_matches_finite_differences() -> None:
    numeric = numerical_jacobian(lambda y: state_rhs(y, 0.0, PROBLEM), Y)
    np.testing.assert_allclose(state_jacobian(Y, PROBLEM), numeric, rtol=1e-6, atol=1e-8)


def test_costate_equation_is_minus_hamiltonian_gradient() -> None:
    target = targets(PROBLEM)
    gradient = numerical_jacobian(lambda y: np.atleast_1d(hamiltonian(y, COSTATE, 0.1, PROBLEM, target)), Y)[0]
    np.testing.assert_allclose(costate_rhs(Y, COSTATE, PROBLEM, target), PROBLEM.rho * COSTATE - gradient, rtol=1e-6, atol=1e-8)


def test_optimal_control_minimizes_hamiltonian_and_respects_bounds() -> None:
    target = targets(PROBLEM)
    grid = np.linspace(0.0, PROBLEM.j_max, 30001)
    values = [hamiltonian(Y, COSTATE, j, PROBLEM, target) for j in grid]
    assert abs(grid[int(np.argmin(values))] - optimal_control(COSTATE[2], PROBLEM)) <= 1e-5
    assert optimal_control(-1.0, PROBLEM) == 0.0
    assert optimal_control(100.0, PROBLEM) == PROBLEM.j_max


def test_uncontrolled_cost_reference() -> None:
    assert uncontrolled_cost(PROBLEM) == pytest.approx(16.649, abs=0.01)


def test_scaled_problem_keeps_baseline_targets() -> None:
    changed = scaled_problem(PROBLEM, "kappa2", 1.05)
    assert changed.params.kappa2 == pytest.approx(21.0)
    assert targets(changed) == targets(PROBLEM)
    assert interior_equilibrium(changed.params).d != pytest.approx(targets(PROBLEM)[1])
    assert scaled_problem(PROBLEM, "horizon", 0.95).horizon == pytest.approx(47.5)


@pytest.mark.slow
def test_pontryagin_reference_values() -> None:
    sweep, optimum = solve_optimal_control(PROBLEM)
    assert optimum.cost == pytest.approx(7.1733, abs=0.01)
    assert sweep.cost == pytest.approx(7.1736, abs=0.01)
    for time, control, debt in ((0.0, 0.245, 3.0), (10.0, 0.062, 1.31), (25.0, 0.041, 0.51), (50.0, 0.011, 0.18)):
        assert np.interp(time, optimum.t, optimum.control) == pytest.approx(control, rel=0.02)
        assert np.interp(time, optimum.t, optimum.state[2]) == pytest.approx(debt, rel=0.02)
    assert total_relief(optimum) == pytest.approx(3.0, rel=0.02)
    assert optimum.state[1].min() == pytest.approx(0.81, rel=0.02)
    assert classify(optimum.state[:, -1], BASE) == "equilibrium"
    assert hamiltonian_minimizer_gap(PROBLEM, optimum) <= PROBLEM.j_max / 3000
    assert np.all(perturbation_cost_changes(PROBLEM, optimum) > 0.0)
