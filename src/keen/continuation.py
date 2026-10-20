import math
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

from keen.derivatives import keen_jacobian
from keen.model import keen_rhs, profit_share
from keen.phase import find_periodic_orbit
from keen.schemas import KeenParams, PeriodicOrbit

type Vector = NDArray[np.float64]


def tangent(jacobian: NDArray[np.float64], previous: Vector) -> Vector:
    augmented = np.vstack([jacobian, previous])
    rhs = np.zeros(jacobian.shape[0] + 1)
    rhs[-1] = 1.0
    t = np.linalg.solve(augmented, rhs)
    return t / np.linalg.norm(t)


def pseudo_arclength(
    residual: Callable[[Vector], Vector],
    jacobian: Callable[[Vector], NDArray[np.float64]],
    start: Vector,
    direction: Vector,
    step: float,
    n_steps: int,
    *,
    tol: float = 1e-12,
    max_newton: int = 15,
) -> NDArray[np.float64]:
    """Tangent predictor and Newton corrector on F(z) = 0, <t, z - z_prev> = step."""
    z = np.asarray(start, dtype=float)
    t = tangent(jacobian(z), np.asarray(direction, dtype=float))
    branch = [z]
    for _ in range(n_steps):
        guess = z + step * t
        for _ in range(max_newton):
            correction = np.linalg.solve(
                np.vstack([jacobian(guess), t]),
                -np.concatenate([residual(guess), [t @ (guess - z) - step]]),
            )
            guess = guess + correction
            if np.linalg.norm(correction) < tol:
                break
        else:
            raise RuntimeError("pseudo-arclength corrector did not converge")
        t = tangent(jacobian(guess), t)
        z = guess
        branch.append(z)
    return np.array(branch)


def keen_kappa2_derivative(y: Vector, p: KeenParams) -> Vector:
    omega, lam, d = y
    pi = profit_share(omega, d, p)
    dkappa = pi * p.kappa1 * math.exp(min(p.kappa2 * pi, 700.0))
    return np.array([0.0, lam * dkappa / p.nu, dkappa * (1.0 - d / p.nu)])


def equilibrium_branch(p: KeenParams, start: Vector, kappa2_end: float, step: float = 0.5) -> NDArray[np.float64]:
    def residual(z: Vector) -> Vector:
        return keen_rhs(0.0, z[:3], p.replace(kappa2=z[3]))

    def jacobian(z: Vector) -> NDArray[np.float64]:
        q = p.replace(kappa2=z[3])
        return np.column_stack([keen_jacobian(0.0, z[:3], q), keen_kappa2_derivative(z[:3], q)])

    z0 = np.append(start, p.kappa2)
    direction = np.array([0.0, 0.0, 0.0, math.copysign(1.0, kappa2_end - p.kappa2)])
    branch = [z0]
    while (branch[-1][3] - kappa2_end) * direction[3] < 0.0:
        piece = pseudo_arclength(residual, jacobian, branch[-1], direction, step, 1)
        direction = piece[-1] - piece[0]
        branch.append(piece[-1])
    return np.array(branch)


def hopf_test_function(z: Vector, p: KeenParams) -> float:
    a1, a2, a3 = np.poly(keen_jacobian(0.0, z[:3], p.replace(kappa2=z[3])))[1:]
    return float(a1 * a2 - a3)


def locate_hopf(branch: NDArray[np.float64], p: KeenParams) -> float:
    values = np.array([hopf_test_function(z, p) for z in branch])
    crossings = np.flatnonzero(values[:-1] * values[1:] < 0.0)
    if crossings.size == 0:
        raise ValueError("no Hopf point on the branch")
    i = int(crossings[0])
    left, right = branch[i], branch[i + 1]

    def along(s: float) -> float:
        guess = left + s * (right - left)
        corrected = _correct_at_fixed_kappa2(guess, p)
        return hopf_test_function(corrected, p)

    s = brentq(along, 0.0, 1.0, xtol=1e-14)
    return float(_correct_at_fixed_kappa2(left + s * (right - left), p)[3])


def _correct_at_fixed_kappa2(z: Vector, p: KeenParams) -> Vector:
    q = p.replace(kappa2=float(z[3]))
    y = z[:3].copy()
    for _ in range(20):
        step = np.linalg.solve(keen_jacobian(0.0, y, q), -keen_rhs(0.0, y, q))
        y = y + step
        if np.linalg.norm(step) < 1e-14:
            break
    return np.append(y, z[3])


def cycle_branch(p: KeenParams, guess: Vector, kappa2_values: Sequence[float]) -> list[PeriodicOrbit]:
    orbits: list[PeriodicOrbit] = []
    for kappa2 in kappa2_values:
        if len(orbits) >= 2:
            a, b = orbits[-2], orbits[-1]
            weight = (kappa2 - b.kappa2) / (b.kappa2 - a.kappa2)
            guess = np.array([b.omega + weight * (b.omega - a.omega), b.d + weight * (b.d - a.d)])
        elif orbits:
            guess = np.array([orbits[-1].omega, orbits[-1].d])
        orbits.append(find_periodic_orbit(guess, p.replace(kappa2=float(kappa2))))
    return orbits
