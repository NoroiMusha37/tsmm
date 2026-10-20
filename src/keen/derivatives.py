import math
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from keen.model import EXP_CAP, investment, phillips, profit_share
from keen.schemas import KeenParams

type Vector = NDArray[np.float64]
type Matrix = NDArray[np.float64]


def phillips_derivative(lam: float, p: KeenParams, order: int = 1) -> float:
    return math.factorial(order + 1) * p.phi1 / (1.0 - lam) ** (order + 2)


def investment_derivative(pi: float, p: KeenParams, order: int = 1) -> float:
    return p.kappa1 * p.kappa2**order * math.exp(min(p.kappa2 * pi, EXP_CAP))


def goodwin_jacobian(t: float, y: Vector, p: KeenParams) -> Matrix:
    omega, lam = y
    return np.array(
        [
            [phillips(lam, p) - p.alpha, omega * phillips_derivative(lam, p)],
            [-lam / p.nu, (1.0 - omega) / p.nu - p.gamma],
        ]
    )


def keen_jacobian(t: float, y: Vector, p: KeenParams) -> Matrix:
    omega, lam, d = y
    pi = profit_share(omega, d, p)
    kappa = investment(pi, p)
    kappa_prime = investment_derivative(pi, p)
    s = 1.0 - d / p.nu
    return np.array(
        [
            [phillips(lam, p) - p.alpha, omega * phillips_derivative(lam, p), 0.0],
            [-lam * kappa_prime / p.nu, kappa / p.nu - p.gamma, -p.r * lam * kappa_prime / p.nu],
            [1.0 - kappa_prime * s, 0.0, p.r + p.delta - kappa / p.nu - p.r * kappa_prime * s],
        ]
    )


def numerical_jacobian(f: Callable[[Vector], Vector], y: Vector, h: float = 1e-6) -> Matrix:
    columns = []
    for i in range(y.size):
        step = np.zeros_like(y)
        step[i] = h * max(1.0, abs(y[i]))
        columns.append((f(y + step) - f(y - step)) / (2.0 * step[i]))
    return np.column_stack(columns)
