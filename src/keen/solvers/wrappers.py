import math
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp

from keen.derivatives import keen_jacobian
from keen.model import keen_rhs
from keen.schemas import KeenParams
from keen.solvers.dopri5 import dopri5
from keen.solvers.schemas import Event, IntegrationResult, Rhs

IMPLICIT_METHODS = frozenset({"Radau", "BDF", "LSODA"})


def make_event(g: Callable[..., float], *, terminal: bool = False, direction: float = 0.0) -> Event:
    g.terminal = terminal
    g.direction = direction
    return g


def debt_threshold(threshold: float = 100.0) -> Event:
    return make_event(lambda t, y, *args: y[2] - threshold, terminal=True, direction=1.0)


def employment_guard(margin: float = 1e-6) -> Event:
    return make_event(lambda t, y, *args: 1.0 - margin - y[1], terminal=True, direction=-1.0)


def integrate(
    fun: Rhs,
    t_span: tuple[float, float],
    y0: ArrayLike,
    *,
    method: str = "DOPRI5",
    args: tuple[object, ...] = (),
    rtol: float = 1e-8,
    atol: float = 1e-10,
    events: Sequence[Event] = (),
    t_eval: ArrayLike | None = None,
    jac: Callable[..., NDArray[np.float64]] | None = None,
    max_step: float = math.inf,
    is_valid: Callable[[NDArray[np.float64]], bool] | None = None,
) -> IntegrationResult:
    if method == "DOPRI5":
        return dopri5(
            fun,
            t_span,
            y0,
            args=args,
            rtol=rtol,
            atol=atol,
            events=events,
            t_eval=t_eval,
            max_step=max_step,
            is_valid=is_valid,
        )
    sol = solve_ivp(
        fun,
        t_span,
        y0,
        method=method,
        args=args,
        rtol=rtol,
        atol=atol,
        events=list(events) or None,
        t_eval=t_eval,
        jac=jac if method in IMPLICIT_METHODS else None,
        max_step=max_step,
    )
    n = np.asarray(y0).size
    return IntegrationResult(
        t=sol.t,
        y=sol.y,
        t_events=list(sol.t_events) if sol.t_events is not None else [],
        y_events=[np.asarray(v).reshape(-1, n) for v in sol.y_events] if sol.y_events is not None else [],
        status=sol.status,
        message=sol.message,
        nfev=sol.nfev,
        nsteps=sol.t.size - 1 if t_eval is None else None,
        nrejected=None,
    )


def in_keen_domain(y: NDArray[np.float64]) -> bool:
    return bool(y[0] > 0.0 and 0.0 < y[1] < 1.0)


def check_keen_domain(y: NDArray[np.float64]) -> None:
    omega, lam = y[0], y[1]
    if not (np.all(omega > 0.0) and np.all(lam > 0.0) and np.all(lam < 1.0)):
        raise ValueError("trajectory left the domain omega > 0, 0 < lambda < 1")


def crisis_time(result: IntegrationResult) -> float | None:
    times = [float(t[0]) for t in result.t_events if t.size]
    return min(times) if times else None


def simulate(
    rhs: Rhs,
    jac: Callable[..., NDArray[np.float64]],
    args: tuple[object, ...],
    y0: ArrayLike,
    t_end: float,
    *,
    method: str = "LSODA",
    rtol: float = 1e-10,
    atol: float = 1e-12,
    threshold: float = 100.0,
    t_eval: ArrayLike | None = None,
) -> IntegrationResult:
    """Integrate until t_end or a crisis: debt above threshold or employment saturated (1 - lambda < 1e-6)."""
    result = integrate(
        rhs,
        (0.0, t_end),
        y0,
        method=method,
        args=args,
        rtol=rtol,
        atol=atol,
        events=(debt_threshold(threshold), employment_guard()),
        t_eval=t_eval,
        jac=jac,
        is_valid=in_keen_domain,
    )
    if not result.success:
        raise RuntimeError(f"integration failed: {result.message}")
    check_keen_domain(result.y)
    return result


def simulate_keen(y0: ArrayLike, t_end: float, p: KeenParams, **options: object) -> IntegrationResult:
    return simulate(keen_rhs, keen_jacobian, (p,), y0, t_end, **options)
