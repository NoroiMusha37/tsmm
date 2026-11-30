import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from keen.derivatives import investment_derivative, phillips_derivative
from keen.equilibria import employment_equilibrium
from keen.model import investment, phillips
from keen.schemas import KeenParams
from keen.solvers.schemas import IntegrationResult
from keen.solvers.wrappers import simulate
from keen.stability import linearization_coefficients


def feedback_rhs(t: float, y: NDArray[np.float64], p: KeenParams, gain: float, lam_target: float) -> NDArray[np.float64]:
    omega, lam, d = y
    pi = 1.0 - omega - p.r * d - gain * (lam - lam_target)
    kappa = investment(pi, p)
    return np.array(
        [
            omega * (phillips(lam, p) - p.alpha),
            lam * (kappa / p.nu - p.gamma),
            kappa * (1.0 - d / p.nu) - pi + p.delta * d,
        ]
    )


def feedback_jacobian(t: float, y: NDArray[np.float64], p: KeenParams, gain: float, lam_target: float) -> NDArray[np.float64]:
    omega, lam, d = y
    pi = 1.0 - omega - p.r * d - gain * (lam - lam_target)
    kappa = investment(pi, p)
    kappa_prime = investment_derivative(pi, p)
    s = 1.0 - d / p.nu
    debt_slope = kappa_prime * s - 1.0
    return np.array(
        [
            [phillips(lam, p) - p.alpha, omega * phillips_derivative(lam, p), 0.0],
            [-lam * kappa_prime / p.nu, kappa / p.nu - p.gamma - gain * lam * kappa_prime / p.nu, -p.r * lam * kappa_prime / p.nu],
            [-debt_slope, -gain * debt_slope, p.r + p.delta - kappa / p.nu - p.r * kappa_prime * s],
        ]
    )


def closed_loop_coefficients(p: KeenParams, gain: float) -> tuple[float, float, float]:
    c = linearization_coefficients(p)
    sigma = p.alpha + p.beta
    return sigma - p.r * c.k2 + c.k1 * gain, c.k0 * c.k1 + sigma * c.k1 * gain, sigma * c.k0 * c.k1


def critical_gain(p: KeenParams) -> float:
    c = linearization_coefficients(p)
    if c.k2 <= 0.0:
        return 0.0
    sigma = p.alpha + p.beta
    a = sigma * c.k1**2
    b = c.k1 * (sigma**2 - p.r * c.k2 * sigma + c.k0 * c.k1)
    free = -p.r * c.k2 * c.k0 * c.k1
    return (-b + math.sqrt(b * b - 4.0 * a * free)) / (2.0 * a)


def approximate_critical_gain(p: KeenParams) -> float:
    c = linearization_coefficients(p)
    return max(p.r * c.k2 / c.k1, 0.0)


def simulate_feedback(y0: ArrayLike, t_end: float, p: KeenParams, gain: float, **options: object) -> IntegrationResult:
    return simulate(feedback_rhs, feedback_jacobian, (p, gain, employment_equilibrium(p)), y0, t_end, **options)
