import contourpy
import numpy as np
from numpy.typing import ArrayLike, NDArray

from keen.model import keen_rhs_compact
from keen.schemas import KeenParams
from keen.solvers.schemas import IntegrationResult
from keen.solvers.wrappers import integrate


def continue_in_compact_coordinates(
    state: ArrayLike, t0: float, t_end: float, p: KeenParams, *, rtol: float = 1e-10, atol: float = 1e-14
) -> IntegrationResult:
    omega, lam, d = np.asarray(state, dtype=float)
    return integrate(
        keen_rhs_compact,
        (t0, t_end),
        [omega, lam, 1.0 / d],
        method="DOPRI5",
        args=(p,),
        rtol=rtol,
        atol=atol,
        is_valid=lambda z: bool(z[0] > 0.0 and 0.0 < z[1] < 1.0 and z[2] > 0.0),
    )


def zero_level_curves(
    x: NDArray[np.float64], y: NDArray[np.float64], values: NDArray[np.float64]
) -> list[NDArray[np.float64]]:
    return [np.asarray(line) for line in contourpy.contour_generator(x, y, values).lines(0.0)]
