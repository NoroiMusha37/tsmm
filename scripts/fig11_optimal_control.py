import numpy as np

from keen.control.optimal import (
    hamiltonian_minimizer_gap,
    perturbation_cost_changes,
    solve_optimal_control,
    targets,
    total_relief,
    uncontrolled_cost,
)
from keen.control.schemas import OptimalControlProblem
from keen.params import BASE
from keen.phase import classify
from keen.plotting import new_figure, save_figure
from keen.results import tex_number, write_numbers
from keen.solvers.wrappers import crisis_time, simulate_keen

T_PLOT = 200.0
CHECK_TIMES = {"Zero": 0.0, "Ten": 10.0, "TwentyFive": 25.0, "Fifty": 50.0}


def main() -> None:
    problem = OptimalControlProblem(params=BASE)
    sweep, optimum = solve_optimal_control(problem)
    free = simulate_keen(problem.x0, T_PLOT, BASE, method="DOPRI5", rtol=1e-10, atol=1e-12)
    after = simulate_keen(optimum.state[:, -1], T_PLOT - problem.horizon, BASE, method="DOPRI5", rtol=1e-10, atol=1e-12)
    changes = perturbation_cost_changes(problem, optimum)
    lam_bar, d_bar = targets(problem)

    fig, axes = new_figure(2, 2, width=7.6, height=5.4)
    control, debt = axes[0]
    employment, wages = axes[1]
    control.plot(optimum.t, optimum.control, color="C0", label="collocation (solve_bvp)")
    control.plot(sweep.t, sweep.control, color="C1", linestyle="dashed", label="forward-backward sweep")
    control.set_ylabel(r"debt relief $j^*$, share of GDP")
    control.legend(fontsize=7)
    series = ((debt, 2, r"debt ratio $d$", d_bar), (employment, 1, r"employment $\lambda$", lam_bar), (wages, 0, r"wage share $\omega$", None))
    for ax, k, label, level in series:
        ax.plot(free.t, free.y[k], color="0.55", label="no policy")
        ax.plot(optimum.t, optimum.state[k], color="C0", label=r"optimal $j^*$ on $[0, T]$")
        ax.plot(after.t + problem.horizon, after.y[k], color="C0", linestyle="dashed", label=r"$j = 0$ after $T$")
        if level is not None:
            ax.axhline(level, color="k", linewidth=0.6, linestyle="dotted")
        ax.set_ylabel(label)
    debt.set_yscale("log")
    debt.legend(fontsize=7)
    for ax in (control, debt, employment, wages):
        ax.axvline(problem.horizon, color="k", linewidth=0.6)
        ax.set_xlabel("t, years")
    control.set_xlim(0.0, problem.horizon)
    save_figure(fig, "fig11_optimal_control")

    lam_path = optimum.state[1]
    values = {
        "PmpCostBvp": tex_number(optimum.cost, 5),
        "PmpCostSweep": tex_number(sweep.cost, 5),
        "PmpCostFree": tex_number(uncontrolled_cost(problem), 5),
        "PmpSweepIterations": str(sweep.iterations),
        "PmpBvpNodes": str(optimum.t.size),
        "PmpRelief": tex_number(total_relief(optimum), 3),
        "PmpMinLambda": tex_number(float(lam_path.min()), 3),
        "PmpHamiltonianGap": tex_number(hamiltonian_minimizer_gap(problem, optimum), 1),
        "PmpPerturbationCases": str(changes.size),
        "PmpPerturbationMin": tex_number(float(changes.min()), 2),
        "PmpPerturbationMax": tex_number(float(changes.max()), 2),
        "PmpFreeCrisisTime": tex_number(float(crisis_time(free)), 3),
        "PmpTargetDebt": tex_number(d_bar, 3),
    }
    for name, time in CHECK_TIMES.items():
        values[f"PmpControl{name}"] = tex_number(float(np.interp(time, optimum.t, optimum.control)), 3)
        values[f"PmpDebt{name}"] = tex_number(float(np.interp(time, optimum.t, optimum.state[2])), 3)
    if not 0.0 < optimum.control.min() <= optimum.control.max() < problem.j_max:
        raise RuntimeError("control bounds became active; update the report text")
    if classify(optimum.state[:, -1], BASE) != "equilibrium":
        raise RuntimeError("uncontrolled continuation after T does not converge to the good equilibrium")
    write_numbers("fig11_optimal_control", values)


if __name__ == "__main__":
    main()
