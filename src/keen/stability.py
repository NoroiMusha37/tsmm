import math

import numpy as np
from numpy.typing import NDArray

from keen.derivatives import keen_jacobian, phillips_derivative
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
