import numpy as np
import pytest

from keen.bifurcation import amplitude_growth, brute_force_diagram, local_extrema
from keen.continuation import cycle_branch, equilibrium_branch, locate_hopf, pseudo_arclength
from keen.equilibria import interior_equilibrium
from keen.params import BASE
from keen.phase import basin_boundary_debt, find_periodic_orbit, poincare_jacobian, poincare_map
from keen.stability import hopf_kappa2

CYCLE_GUESS = (0.68678, 2.0612)


@pytest.fixture(scope="module")
def saddle_cycle():
    return find_periodic_orbit(CYCLE_GUESS, BASE)


def test_saddle_cycle_reference(saddle_cycle) -> None:
    assert saddle_cycle.period == pytest.approx(7.564, rel=1e-2)
    np.testing.assert_allclose(saddle_cycle.omega_range, (0.687, 1.032), rtol=1e-2)
    np.testing.assert_allclose(saddle_cycle.lam_range, (0.770, 0.996), rtol=1e-2)
    np.testing.assert_allclose(saddle_cycle.d_range, (2.03, 2.26), rtol=1e-2)
    np.testing.assert_allclose(saddle_cycle.multipliers, (1.26, 0.56), rtol=1e-2)


def test_saddle_cycle_is_fixed_point_of_poincare_map(saddle_cycle) -> None:
    image, period = poincare_map(np.array([saddle_cycle.omega, saddle_cycle.d]), BASE)
    np.testing.assert_allclose(image, [saddle_cycle.omega, saddle_cycle.d], atol=1e-8)
    assert period == pytest.approx(saddle_cycle.period, rel=1e-8)


def test_poincare_jacobian_off_the_orbit() -> None:
    point, h = np.array([0.70, 2.10]), 1e-5
    image, period = poincare_map(point, BASE)
    columns = [(poincare_map(point + h * e, BASE)[0] - poincare_map(point - h * e, BASE)[0]) / (2.0 * h) for e in np.eye(2)]
    np.testing.assert_allclose(poincare_jacobian(point, image, period, BASE), np.column_stack(columns), rtol=1e-4, atol=1e-5)


def test_poincare_jacobian_has_floquet_multipliers(saddle_cycle) -> None:
    point = np.array([saddle_cycle.omega, saddle_cycle.d])
    values = np.linalg.eigvals(poincare_jacobian(point, point, saddle_cycle.period, BASE))
    np.testing.assert_allclose(np.sort(values.real)[::-1], saddle_cycle.multipliers, rtol=1e-6)


def test_multipliers_match_divergence(saddle_cycle) -> None:
    from keen.derivatives import keen_jacobian
    from keen.phase import orbit_path

    path = orbit_path(saddle_cycle, BASE, points=4001)
    divergence = [np.trace(keen_jacobian(0.0, y, BASE)) for y in path.y.T]
    integral = np.trapezoid(divergence, path.t)
    assert np.prod(saddle_cycle.multipliers) == pytest.approx(np.exp(integral), rel=1e-4)


def test_pseudo_arclength_on_circle() -> None:
    branch = pseudo_arclength(
        lambda z: np.array([z[0] ** 2 + z[1] ** 2 - 1.0]),
        lambda z: np.array([[2.0 * z[0], 2.0 * z[1]]]),
        np.array([1.0, 0.0]),
        np.array([0.0, 1.0]),
        0.1,
        70,
    )
    np.testing.assert_allclose(np.hypot(branch[:, 0], branch[:, 1]), 1.0, atol=1e-12)
    angles = np.unwrap(np.arctan2(branch[:, 1], branch[:, 0]))
    np.testing.assert_allclose(angles[20], 20 * np.arcsin(0.1), rtol=1e-9)
    assert np.all(np.diff(angles) > 0.0)


def test_equilibrium_branch_and_hopf() -> None:
    start = BASE.replace(kappa2=5.0)
    branch = equilibrium_branch(start, np.array(interior_equilibrium(start).state), 120.0)
    assert branch[0, 3] == 5.0 and branch[-1, 3] >= 120.0
    for z in branch[::20]:
        np.testing.assert_allclose(z[:3], interior_equilibrium(BASE.replace(kappa2=z[3])).state, atol=1e-10)
    assert locate_hopf(branch, BASE) == pytest.approx(hopf_kappa2(BASE), abs=1e-9)


def test_local_extrema_and_growth() -> None:
    t = np.linspace(0.0, 20.0, 2001)
    maxima, minima = local_extrema(np.sin(t))
    np.testing.assert_allclose(maxima, 1.0, atol=1e-4)
    np.testing.assert_allclose(minima, -1.0, atol=1e-4)
    assert amplitude_growth(np.exp(0.05 * t) * np.sin(t), 0.0) > 1.01
    assert amplitude_growth(np.exp(-0.05 * t) * np.sin(t), 0.0) < 0.99
    assert amplitude_growth(1e-9 * np.sin(t), 0.0) == 0.0


@pytest.mark.slow
def test_cycle_branch_reference() -> None:
    values = [*np.arange(20.0, 76.0, 2.0), *np.arange(76.0, 81.51, 0.5)]
    orbits = {o.kappa2: o for o in cycle_branch(BASE, np.array(CYCLE_GUESS), values)}
    expected = {30.0: (4.852, 1.148, 0.697), 40.0: (3.539, 1.093, 0.779), 60.0: (2.246, 1.038, 0.871), 80.0: (1.591, 1.003, 0.928), 81.5: (1.554, 1.0003, 0.932)}
    for kappa2, (period, up, down) in expected.items():
        orbit = orbits[kappa2]
        assert (orbit.period, *orbit.multipliers) == pytest.approx((period, up, down), rel=1e-2)


@pytest.mark.slow
def test_basin_boundary_reference() -> None:
    assert basin_boundary_debt(0.9, 0.9, BASE, 2.9, 3.0, tol=1e-5) == pytest.approx(2.95755, abs=1e-3)


@pytest.mark.slow
def test_no_sustained_oscillations() -> None:
    diagram = brute_force_diagram(BASE, [20.0, 60.0, 80.0, 83.0, 100.0])
    assert [s.regime for s in diagram] == ["decaying", "decaying", "decaying", "growing", "crisis"]
