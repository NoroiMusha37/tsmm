import numpy as np
from numpy.typing import NDArray

from keen.schemas import DimensionlessParams, KeenParams

type Real = float | NDArray[np.float64]

EXP_CAP = 700.0


def phillips(lam: Real, p: KeenParams) -> Real:
    return p.phi1 / (1.0 - lam) ** 2 - p.phi0


def investment(pi: Real, p: KeenParams | DimensionlessParams) -> Real:
    return p.kappa0 + p.kappa1 * np.exp(np.minimum(p.kappa2 * pi, EXP_CAP))


def profit_share(omega: Real, d: Real, p: KeenParams) -> Real:
    return 1.0 - omega - p.r * d


def goodwin_rhs(t: float, y: NDArray[np.float64], p: KeenParams) -> NDArray[np.float64]:
    omega, lam = y
    return np.array(
        [
            omega * (phillips(lam, p) - p.alpha),
            lam * ((1.0 - omega) / p.nu - p.gamma),
        ]
    )


def debt_rate(omega: Real, d: Real, p: KeenParams) -> Real:
    pi = profit_share(omega, d, p)
    return investment(pi, p) * (1.0 - d / p.nu) - pi + p.delta * d


def keen_rhs(t: float, y: NDArray[np.float64], p: KeenParams) -> NDArray[np.float64]:
    omega, lam, d = y
    pi = profit_share(omega, d, p)
    kappa = investment(pi, p)
    return np.array(
        [
            omega * (phillips(lam, p) - p.alpha),
            lam * (kappa / p.nu - p.gamma),
            kappa * (1.0 - d / p.nu) - pi + p.delta * d,
        ]
    )


def keen_rhs_dimensionless(
    tau: float, z: NDArray[np.float64], q: DimensionlessParams
) -> NDArray[np.float64]:
    omega, lam, x = z
    kappa = investment(1.0 - omega - q.r_bar * x, q)
    return np.array(
        [
            omega * (q.phi1_bar / (1.0 - lam) ** 2 - q.c_bar),
            lam * (kappa - q.gamma_bar),
            x * (q.r_bar + q.delta_bar - kappa) + kappa - (1.0 - omega),
        ]
    )


def keen_rhs_compact(t: float, z: NDArray[np.float64], p: KeenParams) -> NDArray[np.float64]:
    omega, lam, u = z
    pi = 1.0 - omega - p.r / u if u != 0.0 else -np.inf
    kappa = investment(pi, p)
    return np.array(
        [
            omega * (phillips(lam, p) - p.alpha),
            lam * (kappa / p.nu - p.gamma),
            u * (kappa / p.nu - p.r - p.delta) - u**2 * (kappa - (1.0 - omega)),
        ]
    )


def goodwin_first_integral(omega: Real, lam: Real, p: KeenParams) -> Real:
    omega_bar = 1.0 - p.nu * p.gamma
    return (
        (omega - omega_bar * np.log(omega)) / p.nu
        + p.phi1 * (np.log(lam / (1.0 - lam)) + 1.0 / (1.0 - lam))
        - (p.phi0 + p.alpha) * np.log(lam)
    )
