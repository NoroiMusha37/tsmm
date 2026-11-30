import math
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from keen.derivatives import keen_jacobian, keen_second_derivatives, keen_third_derivatives, phillips_derivative
from keen.equilibria import goodwin_equilibrium, interior_equilibrium
from keen.model import phillips
from keen.schemas import KeenParams, LinearizationCoefficients


def linearization_coefficients(p: KeenParams) -> LinearizationCoefficients:
    eq = interior_equilibrium(p)
    kappa_prime = p.kappa2 * (p.nu * p.gamma - p.kappa0)
    return LinearizationCoefficients(
        k0=eq.omega * phillips_derivative(eq.lam, p),
        k1=eq.lam * kappa_prime / p.nu,
        k2=1.0 - kappa_prime * (1.0 - eq.d / p.nu),
        kappa_prime=kappa_prime,
    )


def characteristic_coefficients(p: KeenParams) -> tuple[float, float, float]:
    c = linearization_coefficients(p)
    sigma = p.alpha + p.beta
    return sigma - p.r * c.k2, c.k0 * c.k1, c.k0 * c.k1 * sigma


def routh_hurwitz_cubic(a1: float, a2: float, a3: float) -> bool:
    return a1 > 0.0 and a3 > 0.0 and a1 * a2 > a3


def interior_eigenvalues(p: KeenParams) -> NDArray[np.complex128]:
    eq = interior_equilibrium(p)
    return np.sort_complex(np.linalg.eigvals(keen_jacobian(0.0, np.array(eq.state), p)))


def boundary_eigenvalues(d0: float, p: KeenParams) -> NDArray[np.float64]:
    return np.sort(np.diag(keen_jacobian(0.0, np.array([0.0, 0.0, d0]), p)))


def bad_equilibrium_eigenvalues(p: KeenParams) -> NDArray[np.float64]:
    return np.array([phillips(0.0, p) - p.alpha, p.kappa0 / p.nu - p.gamma, p.kappa0 / p.nu - p.r - p.delta])


def goodwin_frequency(p: KeenParams) -> float:
    omega_bar, lam_bar = goodwin_equilibrium(p)
    return math.sqrt(omega_bar * phillips_derivative(lam_bar, p) * lam_bar / p.nu)


def oscillatory_eigenvector(jacobian: NDArray[np.float64]) -> tuple[complex, NDArray[np.complex128]]:
    values, vectors = np.linalg.eig(jacobian)
    index = int(np.argmax(values.imag))
    q = vectors[:, index]
    pivot = q[np.argmax(np.abs(q))]
    q = q * (abs(pivot) / pivot)
    return complex(values[index]), q / np.linalg.norm(q)


def oscillatory_shock_direction(p: KeenParams) -> NDArray[np.float64]:
    eq = interior_equilibrium(p)
    _, q = oscillatory_eigenvector(keen_jacobian(0.0, np.array(eq.state), p))
    return q.real / np.linalg.norm(q.real)


def hopf_kappa2(p: KeenParams) -> float:
    a = p.nu * p.gamma - p.kappa0
    return math.log(a / p.kappa1) / (p.nu * p.delta) - (p.alpha + p.beta) / (p.delta * a)


def recalibrated_stability_threshold(p: KeenParams) -> float:
    """Smallest stable kappa2 when kappa1 is refitted so that the equilibrium profit share stays fixed."""
    eq = interior_equilibrium(p)
    return 1.0 / ((p.nu * p.gamma - p.kappa0) * (1.0 - eq.d / p.nu))


def hopf_margin_bound(p: KeenParams) -> float:
    return interior_equilibrium(p).pi / (p.nu * p.delta)


def hopf_transversality(p: KeenParams) -> float:
    at_hopf = p.replace(kappa2=hopf_kappa2(p))
    c = linearization_coefficients(at_hopf)
    sigma = p.alpha + p.beta
    omega_sq = c.k0 * c.k1
    return omega_sq / (2.0 * (omega_sq + sigma**2)) * p.r * (p.nu * p.gamma - p.kappa0) * p.delta / sigma


def first_lyapunov_coefficient(
    a: NDArray[np.float64],
    bilinear: Callable[[NDArray[np.complex128], NDArray[np.complex128]], NDArray[np.complex128]],
    trilinear: Callable[[NDArray[np.complex128], NDArray[np.complex128], NDArray[np.complex128]], NDArray[np.complex128]],
) -> float:
    """Kuznetsov's n-dimensional formula with <q, q> = <p, q> = 1, <x, y> = conj(x) . y."""
    omega0, q = oscillatory_eigenvector(a)
    omega0 = omega0.imag
    values, left = np.linalg.eig(a.T)
    p = left[:, int(np.argmin(np.abs(values + 1j * omega0)))]
    p = p / np.conj(np.vdot(p, q))
    n = a.shape[0]
    term_c = np.vdot(p, trilinear(q, q, q.conj()))
    term_b1 = np.vdot(p, bilinear(q, np.linalg.solve(a, bilinear(q, q.conj()))))
    term_b2 = np.vdot(p, bilinear(q.conj(), np.linalg.solve(2j * omega0 * np.eye(n) - a, bilinear(q, q))))
    return float((term_c - 2.0 * term_b1 + term_b2).real / (2.0 * omega0))


def keen_first_lyapunov_coefficient(p: KeenParams) -> float:
    at_hopf = p.replace(kappa2=hopf_kappa2(p))
    y = np.array(interior_equilibrium(at_hopf).state)
    second = keen_second_derivatives(y, at_hopf)
    third = keen_third_derivatives(y, at_hopf)
    return first_lyapunov_coefficient(
        keen_jacobian(0.0, y, at_hopf),
        lambda u, v: np.einsum("ijk,j,k->i", second, u, v),
        lambda u, v, w: np.einsum("ijkl,j,k,l->i", third, u, v, w),
    )
