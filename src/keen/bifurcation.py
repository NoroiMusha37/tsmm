from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from keen.equilibria import interior_equilibrium
from keen.schemas import DiagramSample, KeenParams
from keen.solvers.wrappers import crisis_time, simulate_keen


def local_extrema(values: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    slope = np.sign(np.diff(values))
    inner = values[1:-1]
    maxima = inner[(slope[:-1] > 0.0) & (slope[1:] < 0.0)]
    minima = inner[(slope[:-1] < 0.0) & (slope[1:] > 0.0)]
    return maxima, minima


def amplitude_growth(values: NDArray[np.float64], centre: float, floor: float = 1e-6) -> float:
    quarter = values.size // 4
    first = np.abs(values[:quarter] - centre).max()
    last = np.abs(values[-quarter:] - centre).max()
    return 0.0 if last < floor else float(last / max(first, floor))


def brute_force_diagram(
    p: KeenParams,
    kappa2_values: Sequence[float],
    *,
    shock: float = 1e-4,
    transient: float = 1000.0,
    horizon: float = 1500.0,
    samples: int = 5001,
) -> list[DiagramSample]:
    diagram = []
    for kappa2 in kappa2_values:
        q = p.replace(kappa2=float(kappa2))
        eq = interior_equilibrium(q)
        result = simulate_keen(
            [eq.omega, eq.lam - shock, eq.d],
            horizon,
            q,
            method="DOPRI5",
            rtol=1e-9,
            atol=1e-11,
            t_eval=np.linspace(transient, horizon, samples),
        )
        t_crisis = crisis_time(result)
        if t_crisis is not None or result.t.size < samples:
            diagram.append(DiagramSample(kappa2=float(kappa2), crisis_time=t_crisis, maxima=[], minima=[], amplitude_growth=None))
            continue
        maxima, minima = local_extrema(result.y[0])
        diagram.append(
            DiagramSample(
                kappa2=float(kappa2),
                crisis_time=None,
                maxima=maxima.tolist(),
                minima=minima.tolist(),
                amplitude_growth=amplitude_growth(result.y[0], eq.omega),
            )
        )
    return diagram
