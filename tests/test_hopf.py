import numpy as np
import pytest
import sympy as sp

from keen.derivatives import keen_jacobian, keen_second_derivatives, keen_third_derivatives
from keen.equilibria import interior_equilibrium
from keen.params import BASE
from keen.solvers.wrappers import crisis_time, simulate_keen
from keen.stability import (
    first_lyapunov_coefficient,
    hopf_kappa2,
    hopf_transversality,
    interior_eigenvalues,
    keen_first_lyapunov_coefficient,
    linearization_coefficients,
    oscillatory_shock_direction,
)


def symbolic_keen():
    omega, lam, d = sp.symbols("omega lambda d")
    p = BASE
    pi = 1 - omega - p.r * d
    kappa = p.kappa0 + p.kappa1 * sp.exp(p.kappa2 * pi)
    gamma = p.alpha + p.beta + p.delta
    f = sp.Array(
        [
            omega * (p.phi1 / (1 - lam) ** 2 - p.phi0 - p.alpha),
            lam * (kappa / p.nu - gamma),
            kappa * (1 - d / p.nu) - pi + p.delta * d,
        ]
    )
    return (omega, lam, d), f


def test_derivative_tensors_match_sympy() -> None:
    variables, f = symbolic_keen()
    second = sp.derive_by_array(sp.derive_by_array(f, variables), variables)
    third = sp.derive_by_array(second, variables)
    point = np.array([0.82, 0.95, 1.3])
    substitution = dict(zip(variables, point))
    expected_second = np.array(second.subs(substitution).tolist(), dtype=float).transpose(2, 1, 0)
    expected_third = np.array(third.subs(substitution).tolist(), dtype=float).transpose(3, 2, 1, 0)
    np.testing.assert_allclose(keen_second_derivatives(point, BASE), expected_second, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(keen_third_derivatives(point, BASE), expected_third, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("a", [-0.3, 0.7])
def test_first_lyapunov_coefficient_on_normal_form(a: float) -> None:
    omega0 = 2.0
    x, y, z = sp.symbols("x y z")
    f = sp.Array([-omega0 * y + a * x * (x**2 + y**2), omega0 * x + a * y * (x**2 + y**2), -z])
    variables = (x, y, z)
    origin = dict.fromkeys(variables, 0.0)
    jacobian = np.array(sp.derive_by_array(f, variables).subs(origin).tolist(), dtype=float).T
    second_sym = sp.derive_by_array(sp.derive_by_array(f, variables), variables)
    second = np.array(second_sym.subs(origin).tolist(), dtype=float).transpose(2, 1, 0)
    third = np.array(sp.derive_by_array(second_sym, variables).subs(origin).tolist(), dtype=float).transpose(3, 2, 1, 0)
    value = first_lyapunov_coefficient(
        jacobian,
        lambda u, v: np.einsum("ijk,j,k->i", second, u, v),
        lambda u, v, w: np.einsum("ijkl,j,k,l->i", third, u, v, w),
    )
    assert value == pytest.approx(2.0 * a / omega0, rel=1e-10)


def test_hopf_point_reference() -> None:
    kappa2 = hopf_kappa2(BASE)
    assert kappa2 == pytest.approx(81.65520, abs=1e-4)
    at_hopf = BASE.replace(kappa2=kappa2)
    assert linearization_coefficients(at_hopf).k2 == pytest.approx(0.0, abs=1e-12)
    eq = interior_equilibrium(at_hopf)
    np.testing.assert_allclose(eq.state, (0.876787, 0.968612, 2.785773), atol=1e-5)
    assert eq.pi == pytest.approx(0.039640, abs=1e-5)
    assert eq.d / BASE.nu == pytest.approx(0.929, abs=1e-3)
    ev = interior_eigenvalues(at_hopf)
    np.testing.assert_allclose(ev, [-0.045, -4.054034j, 4.054034j], atol=1e-5)
    assert 2 * np.pi / ev[-1].imag == pytest.approx(1.550, abs=1e-3)


def test_transversality_analytic_matches_numeric() -> None:
    kappa2, h = hopf_kappa2(BASE), 1e-3
    upper = interior_eigenvalues(BASE.replace(kappa2=kappa2 + h))[-1].real
    lower = interior_eigenvalues(BASE.replace(kappa2=kappa2 - h))[-1].real
    numeric = (upper - lower) / (2 * h)
    assert hopf_transversality(BASE) == pytest.approx(5.72e-4, rel=2e-2)
    assert numeric == pytest.approx(hopf_transversality(BASE), rel=1e-4)


def test_first_lyapunov_coefficient_reference() -> None:
    assert keen_first_lyapunov_coefficient(BASE) == pytest.approx(14.04, rel=1e-2)


def test_first_lyapunov_sign_is_coordinate_independent() -> None:
    at_hopf = BASE.replace(kappa2=hopf_kappa2(BASE))
    y = np.array(interior_equilibrium(at_hopf).state)
    jacobian = keen_jacobian(0.0, y, at_hopf)
    second, third = keen_second_derivatives(y, at_hopf), keen_third_derivatives(y, at_hopf)
    scale = np.diag([2.0, 0.5, 7.0])
    inverse = np.linalg.inv(scale)
    scaled = first_lyapunov_coefficient(
        scale @ jacobian @ inverse,
        lambda u, v: scale @ np.einsum("ijk,j,k->i", second, inverse @ u, inverse @ v),
        lambda u, v, w: scale @ np.einsum("ijkl,j,k,l->i", third, inverse @ u, inverse @ v, inverse @ w),
    )
    original = keen_first_lyapunov_coefficient(BASE)
    assert np.sign(scaled) == np.sign(original)
    assert abs(scaled - original) > 1e-3


def shocked(kappa2: float, amplitude: float) -> float | None:
    p = BASE.replace(kappa2=kappa2)
    y0 = np.array(interior_equilibrium(p).state) + amplitude * oscillatory_shock_direction(p)
    return crisis_time(simulate_keen(y0, 1500.0, p, method="DOPRI5", rtol=1e-9, atol=1e-11))


def test_subcritical_hopf_fast_checks() -> None:
    assert shocked(78.0, 0.03) is not None
    assert shocked(85.0, 0.01) == pytest.approx(225.0, abs=2.0)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("kappa2", "amplitude", "crisis"),
    [(78.0, -0.01, False), (78.0, 0.01, True), (78.0, -0.03, True), (81.0, -0.003, False), (81.0, 0.01, True),
     (81.0, -0.01, True), (85.0, 0.001, True), (85.0, -0.001, True), (85.0, -0.01, True)],
)
def test_subcritical_hopf_shocks(kappa2: float, amplitude: float, crisis: bool) -> None:
    assert (shocked(kappa2, amplitude) is not None) == crisis
