import numpy as np
import pytest

from keen.derivatives import keen_jacobian
from keen.equilibria import boundary_equilibria, goodwin_equilibrium, interior_equilibrium
from keen.model import investment, keen_rhs_compact
from keen.params import BASE
from keen.stability import (
    bad_equilibrium_eigenvalues,
    boundary_eigenvalues,
    characteristic_coefficients,
    goodwin_frequency,
    interior_eigenvalues,
    linearization_coefficients,
    routh_hurwitz_cubic,
)


def test_interior_equilibrium() -> None:
    eq = interior_equilibrium(BASE)
    np.testing.assert_allclose(eq.state, (0.836053, 0.968612, 0.070191), atol=1e-5)
    assert eq.pi == pytest.approx(0.161841, abs=1e-5)
    np.testing.assert_allclose(keen_rhs_compact(0.0, np.array([eq.omega, eq.lam, 1.0 / eq.d]), BASE), 0.0, atol=1e-12)


def test_linearization_coefficients() -> None:
    c = linearization_coefficients(BASE)
    assert c.kappa_prime == pytest.approx(3.4300, abs=1e-5)
    assert (c.k0, c.k1, c.k2) == pytest.approx((3.466077, 1.107446, -2.349748), abs=1e-5)
    assert -(BASE.alpha + BASE.beta) * c.k2 == pytest.approx(0.105739, abs=1e-5)


def test_jacobian_at_interior_equilibrium_has_closed_form() -> None:
    eq = interior_equilibrium(BASE)
    c = linearization_coefficients(BASE)
    expected = [
        [0.0, c.k0, 0.0],
        [-c.k1, 0.0, -BASE.r * c.k1],
        [c.k2, 0.0, BASE.r * c.k2 - (BASE.alpha + BASE.beta)],
    ]
    np.testing.assert_allclose(keen_jacobian(0.0, np.array(eq.state), BASE), expected, atol=1e-12)


def test_characteristic_polynomial_and_stability() -> None:
    a1, a2, a3 = characteristic_coefficients(BASE)
    assert (a1, a2, a3) == pytest.approx((0.115492, 3.838493, 0.172732), abs=1e-5)
    assert routh_hurwitz_cubic(a1, a2, a3)
    roots = np.sort_complex(np.roots([1.0, a1, a2, a3]))
    np.testing.assert_allclose(roots, interior_eigenvalues(BASE), atol=1e-12)


def test_interior_eigenvalues_and_period() -> None:
    ev = interior_eigenvalues(BASE)
    np.testing.assert_allclose(ev, [-0.045037, -0.035228 - 1.958081j, -0.035228 + 1.958081j], atol=1e-5)
    assert 2 * np.pi / ev[-1].imag == pytest.approx(3.209, abs=1e-3)


def test_routh_hurwitz_matches_sign_of_k2() -> None:
    for kappa2 in [10.0, 20.0, 60.0, 80.0, 83.0, 100.0]:
        p = BASE.replace(kappa2=kappa2)
        stable = routh_hurwitz_cubic(*characteristic_coefficients(p))
        assert stable == (linearization_coefficients(p).k2 < 0.0)
        assert stable == bool(np.all(interior_eigenvalues(p).real < 0.0))


def test_boundary_equilibria() -> None:
    roots = boundary_equilibria(BASE)
    np.testing.assert_allclose(roots, [2.999995114, 30.767016452], atol=1e-8)
    np.testing.assert_allclose(boundary_eigenvalues(roots[0], BASE), [-1.8012e5, -0.065, 1.8012e5], rtol=1e-3)
    np.testing.assert_allclose(boundary_eigenvalues(roots[1], BASE), [-0.0650, -0.0467, 0.2062], atol=1e-3)


def test_no_zero_eigenvalues() -> None:
    assert characteristic_coefficients(BASE)[2] != 0.0
    for d0 in boundary_equilibria(BASE):
        assert np.all(np.abs(boundary_eigenvalues(d0, BASE)) > 1e-3)


def test_bad_equilibrium() -> None:
    expected = [-0.065, -0.057167, -0.042167]
    np.testing.assert_allclose(bad_equilibrium_eigenvalues(BASE), expected, atol=1e-6)
    h = 1e-7
    base = keen_rhs_compact(0.0, np.zeros(3), BASE)
    columns = [(keen_rhs_compact(0.0, h * np.eye(3)[i], BASE) - base) / h for i in range(3)]
    np.testing.assert_allclose(np.column_stack(columns), np.diag(expected), atol=1e-6)
    assert BASE.r > BASE.kappa0 / BASE.nu - BASE.delta


def test_goodwin_centre() -> None:
    omega_bar, lam_bar = goodwin_equilibrium(BASE)
    assert (omega_bar, lam_bar) == pytest.approx((0.835, 0.968612), abs=1e-3)
    assert 2 * np.pi / goodwin_frequency(BASE) == pytest.approx(5.943, abs=1e-3)


def test_no_interior_equilibrium_raises() -> None:
    with pytest.raises(ValueError):
        interior_equilibrium(BASE.replace(kappa0=1.0))
    assert float(investment(-1e9, BASE)) == BASE.kappa0
