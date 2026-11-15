import numpy as np

from keen.control.optimal import log_sensitivities, solve_optimal_control
from keen.control.schemas import OptimalControlProblem
from keen.params import BASE
from keen.plotting import new_figure, save_figure
from keen.results import tex_number, write_numbers

PARAMETERS = {
    "r": ("r", "R"),
    "kappa2": (r"\kappa_2", "KappaTwo"),
    "alpha": (r"\alpha", "Alpha"),
    "nu": (r"\nu", "Nu"),
    "control_weight": ("c", "ControlWeight"),
    "debt_weight": ("a_d", "DebtWeight"),
    "rho": (r"\rho", "Rho"),
    "horizon": ("T", "Horizon"),
}


def main() -> None:
    problem = OptimalControlProblem(params=BASE)
    _, baseline = solve_optimal_control(problem, sweep_tol=1e-4)
    sensitivities = log_sensitivities(problem, baseline, list(PARAMETERS))

    fig, axes = new_figure(width=6.4, height=3.6)
    ax = axes[0][0]
    rows = np.arange(len(sensitivities))
    ax.barh(rows + 0.2, [s.cost for s in sensitivities], height=0.4, color="C0", label=r"$J^*$")
    ax.barh(rows - 0.2, [s.relief for s in sensitivities], height=0.4, color="C1", label=r"$\int_0^T j^*\,dt$")
    ax.set_yticks(rows, [f"${PARAMETERS[s.name][0]}$" for s in sensitivities])
    ax.invert_yaxis()
    ax.axvline(0.0, color="k", linewidth=0.6)
    ax.set_xlabel(r"log-sensitivity $\partial \ln(\cdot) / \partial \ln p$")
    ax.legend(fontsize=8)
    save_figure(fig, "fig12_sensitivity")

    values = {}
    for s in sensitivities:
        suffix = PARAMETERS[s.name][1]
        values[f"SensCost{suffix}"] = tex_number(s.cost, 2)
        values[f"SensRelief{suffix}"] = tex_number(s.relief, 2)
    write_numbers("fig12_sensitivity", values)


if __name__ == "__main__":
    main()
