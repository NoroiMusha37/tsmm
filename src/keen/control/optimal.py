import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import OdeSolution, solve_bvp, solve_ivp

from keen.control.schemas import OptimalControlProblem, OptimalSolution, Sensitivity
from keen.equilibria import interior_equilibrium
from keen.model import EXP_CAP, investment

type Array = NDArray[np.float64]


def targets(problem: OptimalControlProblem) -> tuple[float, float]:
    if problem.target is not None:
        return problem.target
    eq = interior_equilibrium(problem.params)
    return eq.lam, eq.d


def to_transformed(x: ArrayLike) -> Array:
    omega, lam, d = np.asarray(x, dtype=float)
    return np.array([np.log(omega), np.log(lam / (1.0 - lam)), d])


def from_transformed(y: ArrayLike) -> Array:
    w, logit, d = np.asarray(y, dtype=float)
    return np.array([np.exp(w), 1.0 / (1.0 + np.exp(-logit)), d])


def _terms(y: Array, problem: OptimalControlProblem) -> tuple[Array, ...]:
    p = problem.params
    w, logit, d = y
    omega, growth = np.exp(w), np.exp(logit)
    pi = 1.0 - omega - p.r * d
    kappa = investment(pi, p)
    kappa_prime = p.kappa1 * p.kappa2 * np.exp(np.minimum(p.kappa2 * pi, EXP_CAP))
    return omega, growth, 1.0 + growth, pi, kappa, kappa_prime, 1.0 - d / p.nu


def state_rhs(y: Array, j: Array | float, problem: OptimalControlProblem) -> Array:
    p = problem.params
    omega, growth, e, pi, kappa, kappa_prime, s = _terms(y, problem)
    return np.array(
        [
            p.phi1 * e**2 - p.phi0 - p.alpha,
            (kappa / p.nu - p.gamma) * e,
            kappa * s - pi + p.delta * y[2] - j,
        ]
    )


def state_jacobian(y: Array, problem: OptimalControlProblem) -> Array:
    p = problem.params
    omega, growth, e, pi, kappa, kappa_prime, s = _terms(y, problem)
    zero = np.zeros_like(omega)
    return np.array(
        [
            [zero, 2.0 * p.phi1 * e * growth, zero],
            [-kappa_prime / p.nu * omega * e, (kappa / p.nu - p.gamma) * growth, -kappa_prime / p.nu * p.r * e],
            [omega * (1.0 - kappa_prime * s), zero, -p.r * kappa_prime * s - kappa / p.nu + p.r + p.delta],
        ]
    )


def costate_rhs(y: Array, costate: Array, problem: OptimalControlProblem, target: tuple[float, float]) -> Array:
    lam_bar, d_bar = target
    lam = 1.0 / (1.0 + np.exp(-y[1]))
    gradient = np.array([np.zeros_like(lam), 2.0 * (lam - lam_bar) * lam * (1.0 - lam), 2.0 * problem.debt_weight * (y[2] - d_bar)])
    return problem.rho * costate - gradient - np.einsum("ji...,j...->i...", state_jacobian(y, problem), costate)


def optimal_control(costate_d: Array | float, problem: OptimalControlProblem) -> Array:
    return np.clip(np.asarray(costate_d) / (2.0 * problem.control_weight), 0.0, problem.j_max)


def running_cost(y: Array, j: Array | float, problem: OptimalControlProblem, target: tuple[float, float]) -> Array:
    lam_bar, d_bar = target
    lam = 1.0 / (1.0 + np.exp(-y[1]))
    return (lam - lam_bar) ** 2 + problem.debt_weight * (y[2] - d_bar) ** 2 + problem.control_weight * np.asarray(j) ** 2


def hamiltonian(y: Array, costate: Array, j: Array | float, problem: OptimalControlProblem, target: tuple[float, float]) -> Array:
    return running_cost(y, j, problem, target) + np.sum(costate * state_rhs(y, j, problem), axis=0)


def simulate_controlled(
    problem: OptimalControlProblem, t: Array, j: Array, *, rtol: float = 1e-10, atol: float = 1e-12
) -> tuple[OdeSolution, float]:
    """Forward state with piecewise-linear j(t) and the discounted cost as a quadrature; returns (dense solution, cost)."""
    target = targets(problem)

    def rhs(time: float, z: Array) -> Array:
        control = np.interp(time, t, j)
        y = z[:3]
        return np.append(state_rhs(y, control, problem), np.exp(-problem.rho * time) * running_cost(y, control, problem, target))

    z0 = np.append(to_transformed(problem.x0), 0.0)
    result = solve_ivp(rhs, (0.0, problem.horizon), z0, method="LSODA", rtol=rtol, atol=atol, dense_output=True)
    if not result.success:
        raise RuntimeError(result.message)
    terminal = problem.terminal_weight * (result.y[2, -1] - target[1]) ** 2
    return result.sol, float(result.y[3, -1] + np.exp(-problem.rho * problem.horizon) * terminal)


def _terminal_costate(d_end: float, problem: OptimalControlProblem, target: tuple[float, float]) -> Array:
    return np.array([0.0, 0.0, 2.0 * problem.terminal_weight * (d_end - target[1])])


def forward_backward_sweep(
    problem: OptimalControlProblem,
    *,
    nodes: int = 2001,
    relaxation: float = 0.2,
    tol: float = 1e-7,
    max_iter: int = 3000,
    initial: Array | None = None,
) -> OptimalSolution:
    """Forward-backward sweep: state forward, costate backward, relaxed control update until it stops changing."""
    target = targets(problem)
    t = np.linspace(0.0, problem.horizon, nodes)
    j = np.zeros(nodes) if initial is None else np.asarray(initial, dtype=float)
    for iteration in range(1, max_iter + 1):
        sol, _ = simulate_controlled(problem, t, j)
        backward = solve_ivp(
            lambda time, q: costate_rhs(sol(time)[:3], q, problem, target),
            (problem.horizon, 0.0),
            _terminal_costate(sol(problem.horizon)[2], problem, target),
            method="LSODA",
            rtol=1e-10,
            atol=1e-12,
            t_eval=t[::-1],
        )
        costate = backward.y[:, ::-1]
        updated = (1.0 - relaxation) * j + relaxation * optimal_control(costate[2], problem)
        change = np.linalg.norm(updated - j) / max(np.linalg.norm(updated), 1e-12)
        j = updated
        if change < tol:
            break
    else:
        raise RuntimeError("forward-backward sweep did not converge")
    sol, cost = simulate_controlled(problem, t, j)
    return OptimalSolution(t=t, state=from_transformed(sol(t)[:3]), costate=costate, control=j, cost=cost, iterations=iteration)


def solve_pmp_bvp(problem: OptimalControlProblem, guess: OptimalSolution, *, tol: float = 1e-6, max_nodes: int = 100000) -> OptimalSolution:
    target = targets(problem)
    y0 = to_transformed(problem.x0)

    def rhs(time: Array, z: Array) -> Array:
        y, costate = z[:3], z[3:]
        return np.vstack([state_rhs(y, optimal_control(costate[2], problem), problem), costate_rhs(y, costate, problem, target)])

    def boundary(left: Array, right: Array) -> Array:
        return np.concatenate([left[:3] - y0, right[3:] - _terminal_costate(right[2], problem, target)])

    mesh = guess.t * problem.horizon / guess.t[-1]
    result = solve_bvp(rhs, boundary, mesh, np.vstack([to_transformed(guess.state), guess.costate]), tol=tol, max_nodes=max_nodes)
    if not result.success:
        raise RuntimeError(result.message)
    j = optimal_control(result.y[5], problem)
    _, cost = simulate_controlled(problem, result.x, j)
    return OptimalSolution(t=result.x, state=from_transformed(result.y[:3]), costate=result.y[3:], control=j, cost=cost, iterations=result.niter)


def uncontrolled_cost(problem: OptimalControlProblem) -> float:
    t = np.array([0.0, problem.horizon])
    return simulate_controlled(problem, t, np.zeros(2))[1]


def total_relief(solution: OptimalSolution) -> float:
    return float(np.trapezoid(solution.control, solution.t))


def hamiltonian_minimizer_gap(problem: OptimalControlProblem, solution: OptimalSolution, *, grid: int = 3001) -> float:
    target = targets(problem)
    candidates = np.linspace(0.0, problem.j_max, grid)
    base = hamiltonian(to_transformed(solution.state), solution.costate, 0.0, problem, target)
    values = base + problem.control_weight * candidates[:, None] ** 2 - candidates[:, None] * solution.costate[2]
    return float(np.max(np.abs(candidates[np.argmin(values, axis=0)] - solution.control)))


def perturbation_cost_changes(
    problem: OptimalControlProblem, solution: OptimalSolution, *, cases: int = 12, amplitude: float = 0.01, modes: int = 4, seed: int = 0
) -> Array:
    rng = np.random.default_rng(seed)
    phase = np.pi * solution.t / problem.horizon
    changes = []
    for _ in range(cases):
        shape = sum(rng.normal() * np.sin(k * phase) + rng.normal() * np.cos(k * phase) for k in range(1, modes + 1))
        perturbed = np.clip(solution.control + amplitude * shape / np.max(np.abs(shape)), 0.0, problem.j_max)
        changes.append(simulate_controlled(problem, solution.t, perturbed)[1] - solution.cost)
    return np.array(changes)


MODEL_PARAMETERS = frozenset({"r", "kappa2", "alpha", "nu"})


def scaled_problem(problem: OptimalControlProblem, name: str, factor: float) -> OptimalControlProblem:
    fixed = problem.replace(target=targets(problem))
    if name in MODEL_PARAMETERS:
        return fixed.replace(params=problem.params.replace(**{name: getattr(problem.params, name) * factor}))
    return fixed.replace(**{name: getattr(problem, name) * factor})


def solve_optimal_control(
    problem: OptimalControlProblem, *, warm_start: OptimalSolution | None = None, sweep_tol: float = 1e-7, nodes: int = 2001
) -> tuple[OptimalSolution, OptimalSolution]:
    """Forward-backward sweep (optionally warm-started from another solution), polished by collocation."""
    initial = None
    if warm_start is not None:
        initial = np.interp(np.linspace(0.0, problem.horizon, nodes), warm_start.t * problem.horizon / warm_start.t[-1], warm_start.control)
    sweep = forward_backward_sweep(problem, nodes=nodes, tol=sweep_tol, initial=initial)
    return sweep, solve_pmp_bvp(problem, sweep)


def log_sensitivities(
    problem: OptimalControlProblem, baseline: OptimalSolution, names: list[str], *, step: float = 0.05
) -> list[Sensitivity]:
    """Central-difference d ln J* / d ln p and d ln(total relief) / d ln p; targets stay at the baseline values."""
    width = np.log(1.0 + step) - np.log(1.0 - step)
    result = []
    for name in names:
        up, down = (
            solve_optimal_control(scaled_problem(problem, name, 1.0 + sign * step), warm_start=baseline, sweep_tol=1e-4)[1]
            for sign in (1.0, -1.0)
        )
        result.append(
            Sensitivity(
                name=name,
                cost=float(np.log(up.cost / down.cost) / width),
                relief=float(np.log(total_relief(up) / total_relief(down)) / width),
            )
        )
    return result
