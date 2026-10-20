import math
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

from keen.solvers.schemas import Event, IntegrationResult, Rhs

type Vector = NDArray[np.float64]

C = np.array([0.0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0])
A = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [1 / 5, 0.0, 0.0, 0.0, 0.0],
        [3 / 40, 9 / 40, 0.0, 0.0, 0.0],
        [44 / 45, -56 / 15, 32 / 9, 0.0, 0.0],
        [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729, 0.0],
        [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656],
    ]
)
B = np.array([35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84])
E = np.array([71 / 57600, 0.0, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40])
P = np.array(
    [
        [1.0, -8048581381 / 2820520608, 8663915743 / 2820520608, -12715105075 / 11282082432],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 131558114200 / 32700410799, -68118460800 / 10900136933, 87487479700 / 32700410799],
        [0.0, -1754552775 / 470086768, 14199869525 / 1410260304, -10690763975 / 1880347072],
        [0.0, 127303824393 / 49829197408, -318862633887 / 49829197408, 701980252875 / 199316789632],
        [0.0, -282668133 / 205662961, 2019193451 / 616988883, -1453857185 / 822651844],
        [0.0, 40617522 / 29380423, -110615467 / 29380423, 69997945 / 29380423],
    ]
)

SAFETY = 0.9
MIN_FACTOR = 0.2
MAX_FACTOR = 10.0
BETA = 0.04
EXPONENT = 0.2 - 0.75 * BETA


def dopri5_step(f: Callable[[float, Vector], Vector], t: float, y: Vector, h: float, f0: Vector) -> tuple[Vector, NDArray[np.float64], Vector]:
    """One Dormand–Prince step: returns y(t + h), the 7 stages (last = f(t + h, y_new)) and the error estimate."""
    k = np.empty((7, y.size))
    k[0] = f0
    for i in range(1, 6):
        k[i] = f(t + C[i] * h, y + h * (A[i, :i] @ k[:i]))
    y_new = y + h * (B @ k[:6])
    k[6] = f(t + h, y_new)
    return y_new, k, h * (E @ k)


def dense_output(y: Vector, h: float, k: NDArray[np.float64], theta: float) -> Vector:
    powers = theta ** np.arange(1, 5)
    return y + h * (k.T @ (P @ powers))


def _rms(x: Vector) -> float:
    return float(np.sqrt(np.mean(x * x)))


def initial_step(
    f: Callable[[float, Vector], Vector], t0: float, y0: Vector, f0: Vector, sign: float, rtol: float, atol: float
) -> float:
    scale = atol + np.abs(y0) * rtol
    d0, d1 = _rms(y0 / scale), _rms(f0 / scale)
    h0 = 1e-6 if d0 < 1e-5 or d1 < 1e-5 else 0.01 * d0 / d1
    f1 = f(t0 + sign * h0, y0 + sign * h0 * f0)
    d2 = _rms((f1 - f0) / scale) / h0
    if max(d1, d2) <= 1e-15:
        h1 = max(1e-6, h0 * 1e-3)
    else:
        h1 = (0.01 / max(d1, d2)) ** 0.2
    return min(100 * h0, h1)


def _crossing(previous: float, current: float, direction: float) -> bool:
    if previous == 0.0 or previous * current > 0.0:
        return False
    rising = current > previous
    return direction == 0.0 or (direction > 0.0) == rising


def dopri5(
    fun: Rhs,
    t_span: tuple[float, float],
    y0: ArrayLike,
    *,
    args: tuple[object, ...] = (),
    rtol: float = 1e-6,
    atol: float = 1e-9,
    events: Sequence[Event] = (),
    t_eval: ArrayLike | None = None,
    first_step: float | None = None,
    max_step: float = math.inf,
    max_steps: int = 1_000_000,
    is_valid: Callable[[Vector], bool] | None = None,
) -> IntegrationResult:
    """Adaptive Dormand–Prince 5(4) with PI step control, dense output and event location."""
    t, t_end = float(t_span[0]), float(t_span[1])
    if t_end == t:
        raise ValueError("t_span must have positive length")
    sign = math.copysign(1.0, t_end - t)

    def f(time: float, state: Vector) -> Vector:
        return np.asarray(fun(time, state, *args), dtype=float)

    y = np.array(y0, dtype=float)
    fy = f(t, y)
    nfev, nsteps, nrejected = 1, 0, 0
    if not np.all(np.isfinite(fy)):
        raise FloatingPointError("right-hand side is not finite at the initial point")

    grid = None if t_eval is None else np.asarray(t_eval, dtype=float)
    if grid is not None and np.any(sign * np.diff(grid) < 0.0):
        raise ValueError("t_eval must be sorted in the direction of integration")
    grid_index = 0
    ts: list[float] = []
    ys: list[Vector] = []
    if grid is None:
        ts.append(t)
        ys.append(y.copy())
    else:
        while grid_index < grid.size and grid[grid_index] == t:
            ts.append(t)
            ys.append(y.copy())
            grid_index += 1

    g_previous = [float(g(t, y, *args)) for g in events]
    t_events: list[list[float]] = [[] for _ in events]
    y_events: list[list[Vector]] = [[] for _ in events]

    if first_step is None:
        h = initial_step(f, t, y, fy, sign, rtol, atol)
        nfev += 1
    else:
        h = first_step
    h = min(h, max_step)
    error_old = 1e-4
    rejected_last = False
    status, message = 0, "reached the end of the interval"

    while True:
        if nsteps + nrejected >= max_steps:
            status, message = -1, "maximum number of steps exceeded"
            break
        h = min(h, abs(t_end - t))
        if h <= 10.0 * np.finfo(float).eps * max(abs(t), 1.0):
            status, message = -1, "step size became too small"
            break
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            y_new, k, error = dopri5_step(f, t, y, sign * h, fy)
        nfev += 6
        valid = np.all(np.isfinite(y_new)) and np.all(np.isfinite(error)) and (is_valid is None or is_valid(y_new))
        if not valid:
            h *= MIN_FACTOR
            nrejected += 1
            rejected_last = True
            continue
        scale = atol + rtol * np.maximum(np.abs(y), np.abs(y_new))
        error_norm = _rms(error / scale)
        if error_norm > 1.0:
            h *= max(MIN_FACTOR, SAFETY * error_norm**-EXPONENT)
            nrejected += 1
            rejected_last = True
            continue

        nsteps += 1
        t_new = t + sign * h
        if t_new * sign > t_end * sign or abs(t_end - t_new) <= 10.0 * np.finfo(float).eps * max(abs(t_end), 1.0):
            t_new = t_end

        def interpolate(theta: float) -> Vector:
            return dense_output(y, sign * h, k, theta)

        stop_time = None
        g_new = [float(g(t_new, y_new, *args)) for g in events]
        for i, g in enumerate(events):
            if not _crossing(g_previous[i], g_new[i], g.direction):
                continue
            theta = brentq(lambda s: float(g(t + s * (t_new - t), interpolate(s), *args)), 0.0, 1.0, xtol=1e-14)
            t_root = t + theta * (t_new - t)
            t_events[i].append(t_root)
            y_events[i].append(interpolate(theta))
            if g.terminal and (stop_time is None or sign * t_root < sign * stop_time[0]):
                stop_time = (t_root, theta)
        g_previous = g_new

        horizon = t_new if stop_time is None else stop_time[0]
        if grid is None:
            ts.append(horizon)
            ys.append(y_new.copy() if stop_time is None else interpolate(stop_time[1]))
        else:
            while grid_index < grid.size and sign * grid[grid_index] <= sign * horizon:
                ts.append(float(grid[grid_index]))
                ys.append(interpolate((grid[grid_index] - t) / (t_new - t)))
                grid_index += 1

        if stop_time is not None:
            for i in range(len(events)):
                keep = [j for j, tr in enumerate(t_events[i]) if sign * tr <= sign * stop_time[0]]
                t_events[i] = [t_events[i][j] for j in keep]
                y_events[i] = [y_events[i][j] for j in keep]
            status, message = 1, "a termination event occurred"
            break

        factor = MAX_FACTOR if error_norm == 0.0 else SAFETY * error_norm**-EXPONENT * error_old**BETA
        factor = min(MAX_FACTOR, max(MIN_FACTOR, factor))
        if rejected_last:
            factor = min(factor, 1.0)
        error_old = max(error_norm, 1e-4)
        rejected_last = False
        t, y, fy = t_new, y_new, k[6]
        h = min(h * factor, max_step)
        if t == t_end:
            break

    return IntegrationResult(
        t=np.array(ts),
        y=np.array(ys).T.reshape(y.size, len(ts)),
        t_events=[np.array(v) for v in t_events],
        y_events=[np.array(v).reshape(len(v), y.size) for v in y_events],
        status=status,
        message=message,
        nfev=nfev,
        nsteps=nsteps,
        nrejected=nrejected,
    )
