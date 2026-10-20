import math

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

from keen.model import investment
from keen.schemas import InteriorEquilibrium, KeenParams


def employment_equilibrium(p: KeenParams) -> float:
    return 1.0 - math.sqrt(p.phi1 / (p.alpha + p.phi0))


def goodwin_equilibrium(p: KeenParams) -> tuple[float, float]:
    return 1.0 - p.nu * p.gamma, employment_equilibrium(p)


def equilibrium_profit_share(p: KeenParams) -> float:
    target = p.nu * p.gamma
    if target <= p.kappa0:
        raise ValueError("no interior equilibrium: nu * gamma <= kappa0")
    return math.log((target - p.kappa0) / p.kappa1) / p.kappa2


def interior_equilibrium(p: KeenParams) -> InteriorEquilibrium:
    pi = equilibrium_profit_share(p)
    d = (p.nu * p.gamma - pi) / (p.alpha + p.beta)
    return InteriorEquilibrium(omega=1.0 - pi - p.r * d, lam=employment_equilibrium(p), d=d, pi=pi)


def boundary_debt_residual(d: float | NDArray[np.float64], p: KeenParams) -> float | NDArray[np.float64]:
    kappa = investment(1.0 - p.r * d, p)
    return d * (p.r - kappa / p.nu + p.delta) + kappa - 1.0


def boundary_equilibria(
    p: KeenParams, d_min: float = -100.0, d_max: float = 1000.0, points: int = 200_001
) -> list[float]:
    grid = np.linspace(d_min, d_max, points)
    values = boundary_debt_residual(grid, p)
    roots = [float(x) for x in grid[values == 0.0]]
    for i in np.flatnonzero(values[:-1] * values[1:] < 0.0):
        roots.append(brentq(boundary_debt_residual, grid[i], grid[i + 1], args=(p,), xtol=1e-14))
    return sorted(roots)
