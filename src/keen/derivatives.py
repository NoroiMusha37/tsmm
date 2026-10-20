import itertools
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


def _symmetric(shape: tuple[int, ...], entries: dict[tuple[int, ...], float]) -> NDArray[np.float64]:
    tensor = np.zeros(shape)
    for index, value in entries.items():
        for permutation in set(itertools.permutations(index[1:])):
            tensor[(index[0], *permutation)] = value
    return tensor


def keen_second_derivatives(y: Vector, p: KeenParams) -> NDArray[np.float64]:
    omega, lam, d = y
    pi = profit_share(omega, d, p)
    k1, k2 = investment_derivative(pi, p, 1), investment_derivative(pi, p, 2)
    s = 1.0 - d / p.nu
    r, nu = p.r, p.nu
    return _symmetric(
        (3, 3, 3),
        {
            (0, 0, 1): phillips_derivative(lam, p, 1),
            (0, 1, 1): omega * phillips_derivative(lam, p, 2),
            (1, 0, 0): lam * k2 / nu,
            (1, 0, 1): -k1 / nu,
            (1, 0, 2): r * lam * k2 / nu,
            (1, 1, 2): -r * k1 / nu,
            (1, 2, 2): r**2 * lam * k2 / nu,
            (2, 0, 0): k2 * s,
            (2, 0, 2): r * k2 * s + k1 / nu,
            (2, 2, 2): r**2 * k2 * s + 2.0 * r * k1 / nu,
        },
    )


def keen_third_derivatives(y: Vector, p: KeenParams) -> NDArray[np.float64]:
    omega, lam, d = y
    pi = profit_share(omega, d, p)
    k2, k3 = investment_derivative(pi, p, 2), investment_derivative(pi, p, 3)
    s = 1.0 - d / p.nu
    r, nu = p.r, p.nu
    return _symmetric(
        (3, 3, 3, 3),
        {
            (0, 0, 1, 1): phillips_derivative(lam, p, 2),
            (0, 1, 1, 1): omega * phillips_derivative(lam, p, 3),
            (1, 0, 0, 0): -lam * k3 / nu,
            (1, 0, 0, 1): k2 / nu,
            (1, 0, 0, 2): -r * lam * k3 / nu,
            (1, 0, 1, 2): r * k2 / nu,
            (1, 0, 2, 2): -(r**2) * lam * k3 / nu,
            (1, 1, 2, 2): r**2 * k2 / nu,
            (1, 2, 2, 2): -(r**3) * lam * k3 / nu,
            (2, 0, 0, 0): -k3 * s,
            (2, 0, 0, 2): -r * k3 * s - k2 / nu,
            (2, 0, 2, 2): -(r**2) * k3 * s - 2.0 * r * k2 / nu,
            (2, 2, 2, 2): -(r**3) * k3 * s - 3.0 * r**2 * k2 / nu,
        },
    )
