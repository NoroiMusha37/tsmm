import contourpy
import numpy as np
from numpy.typing import ArrayLike, NDArray

from keen.derivatives import keen_jacobian
from keen.equilibria import employment_equilibrium, interior_equilibrium
from keen.model import keen_rhs, keen_rhs_compact
from keen.schemas import KeenParams, PeriodicOrbit
from keen.solvers.dopri5 import dopri5
from keen.solvers.schemas import IntegrationResult
from keen.solvers.wrappers import crisis_time, debt_threshold, in_keen_domain, integrate, make_event, simulate_keen

type Vector = NDArray[np.float64]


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


def zero_level_curves(x: Vector, y: Vector, values: NDArray[np.float64]) -> list[NDArray[np.float64]]:
    return [np.asarray(line) for line in contourpy.contour_generator(x, y, values).lines(0.0)]


def poincare_map(point: Vector, p: KeenParams, *, rtol: float = 1e-11, atol: float = 1e-13, t_max: float = 100.0) -> tuple[Vector, float]:
    """First upward return of (omega, d) to the section lambda = lambda_bar, and the return time."""
    lam_bar = employment_equilibrium(p)
    section = make_event(lambda t, y, *args: y[1] - lam_bar, terminal=True, direction=1.0)
    result = dopri5(
        keen_rhs,
        (0.0, t_max),
        [point[0], lam_bar, point[1]],
        args=(p,),
        rtol=rtol,
        atol=atol,
        events=(section, debt_threshold(50.0)),
        is_valid=in_keen_domain,
    )
    if result.t_events[0].size == 0:
        raise RuntimeError("trajectory did not return to the Poincaré section")
    y = result.y_events[0][0]
    return np.array([y[0], y[2]]), float(result.t_events[0][0])


def monodromy(start: Vector, period: float, p: KeenParams) -> NDArray[np.float64]:
    def variational(t: float, z: Vector) -> Vector:
        y, phi = z[:3], z[3:].reshape(3, 3)
        return np.concatenate([keen_rhs(t, y, p), (keen_jacobian(t, y, p) @ phi).ravel()])

    z0 = np.concatenate([start, np.eye(3).ravel()])
    result = dopri5(variational, (0.0, period), z0, rtol=1e-11, atol=1e-13)
    return result.y[3:, -1].reshape(3, 3)


def poincare_jacobian(point: Vector, image: Vector, period: float, p: KeenParams) -> NDArray[np.float64]:
    """Monodromy projected along the flow at the image point onto the section lambda = lambda_bar."""
    lam_bar = employment_equilibrium(p)
    phi = monodromy(np.array([point[0], lam_bar, point[1]]), period, p)
    flow = keen_rhs(0.0, np.array([image[0], lam_bar, image[1]]), p)
    projected = phi - np.outer(flow, phi[1]) / flow[1]
    return projected[np.ix_([0, 2], [0, 2])]


def find_periodic_orbit(guess: ArrayLike, p: KeenParams, *, tol: float = 1e-10, max_iter: int = 30) -> PeriodicOrbit:
    """Newton iteration on the Poincaré map with its Jacobian from the variational equation."""
    x = np.asarray(guess, dtype=float)
    for _ in range(max_iter):
        image, period = poincare_map(x, p)
        residual = image - x
        if np.linalg.norm(residual) < tol:
            break
        x = x - np.linalg.solve(poincare_jacobian(x, image, period, p) - np.eye(2), residual)
    else:
        raise RuntimeError("Newton iteration for the periodic orbit did not converge")
    return describe_orbit(x, period, p)


def describe_orbit(point: Vector, period: float, p: KeenParams) -> PeriodicOrbit:
    start = np.array([point[0], employment_equilibrium(p), point[1]])
    phi = monodromy(start, period, p)
    values, vectors = np.linalg.eig(phi)
    flow = keen_rhs(0.0, start, p)
    alignment = np.abs(flow @ vectors) / (np.linalg.norm(flow) * np.linalg.norm(vectors, axis=0))
    nontrivial = np.sort(np.delete(values, int(np.argmax(alignment))).real)[::-1]
    path = dopri5(keen_rhs, (0.0, period), start, args=(p,), rtol=1e-11, atol=1e-13, t_eval=np.linspace(0.0, period, 2001))
    return PeriodicOrbit(
        kappa2=p.kappa2,
        omega=float(point[0]),
        d=float(point[1]),
        period=period,
        multipliers=(float(nontrivial[0]), float(nontrivial[1])),
        omega_range=(float(path.y[0].min()), float(path.y[0].max())),
        lam_range=(float(path.y[1].min()), float(path.y[1].max())),
        d_range=(float(path.y[2].min()), float(path.y[2].max())),
    )


def orbit_path(orbit: PeriodicOrbit, p: KeenParams, points: int = 2001) -> IntegrationResult:
    start = [orbit.omega, employment_equilibrium(p), orbit.d]
    return dopri5(keen_rhs, (0.0, orbit.period), start, args=(p,), rtol=1e-11, atol=1e-13, t_eval=np.linspace(0.0, orbit.period, points))


def stable_manifold(
    orbit: PeriodicOrbit, p: KeenParams, *, seeds: int = 24, offset: float = 1e-4, t_back: float = 40.0
) -> list[NDArray[np.float64]]:
    start = np.array([orbit.omega, employment_equilibrium(p), orbit.d])
    phi = monodromy(start, orbit.period, p)
    values, vectors = np.linalg.eig(phi)
    stable = vectors[:, int(np.argmin(np.abs(values.real - orbit.multipliers[1])))].real
    curves = []
    for t_seed in np.linspace(0.0, orbit.period, seeds, endpoint=False):
        if t_seed > 0.0:
            moved = dopri5(
                lambda t, z: np.concatenate([keen_rhs(t, z[:3], p), keen_jacobian(t, z[:3], p) @ z[3:]]),
                (0.0, t_seed),
                np.concatenate([start, stable]),
                rtol=1e-11,
                atol=1e-13,
            )
            point, direction = moved.y[:3, -1], moved.y[3:, -1]
        else:
            point, direction = start, stable
        for sign in (1.0, -1.0):
            seed = point + sign * offset * direction / np.linalg.norm(direction)
            back = dopri5(keen_rhs, (0.0, -t_back), seed, args=(p,), rtol=1e-10, atol=1e-12, is_valid=in_keen_domain)
            curves.append(back.y)
    return curves


def classify(y0: ArrayLike, p: KeenParams, *, horizon: float = 1500.0, radius: float = 1e-3) -> str:
    result = simulate_keen(y0, horizon, p, method="DOPRI5", rtol=1e-10, atol=1e-12)
    if crisis_time(result) is not None:
        return "crisis"
    distance = np.linalg.norm(result.y[:, -1] - np.array(interior_equilibrium(p).state))
    return "equilibrium" if distance < radius else "undetermined"


def basin_boundary_debt(
    omega0: float, lam0: float, p: KeenParams, low: float, high: float, *, tol: float = 1e-6, horizon: float = 1500.0
) -> float:
    if classify([omega0, lam0, low], p, horizon=horizon) != "equilibrium":
        raise ValueError("lower bracket does not converge to the equilibrium")
    if classify([omega0, lam0, high], p, horizon=horizon) != "crisis":
        raise ValueError("upper bracket does not end in a crisis")
    while high - low > tol:
        middle = 0.5 * (low + high)
        outcome = classify([omega0, lam0, middle], p, horizon=horizon)
        if outcome == "undetermined":
            raise RuntimeError(f"undetermined outcome at d0 = {middle}; increase the horizon")
        if outcome == "crisis":
            high = middle
        else:
            low = middle
    return 0.5 * (low + high)
