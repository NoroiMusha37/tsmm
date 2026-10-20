import numpy as np

from keen.model import investment, profit_share
from keen.params import BASE
from keen.phase import continue_in_compact_coordinates
from keen.plotting import new_figure, save_figure
from keen.results import tex_number, write_numbers
from keen.solvers.wrappers import simulate_keen

Y0 = (0.75, 0.70, 0.1)
THRESHOLD = 100.0
T_END = 300.0


def main() -> None:
    first = simulate_keen(Y0, T_END, BASE, method="DOPRI5", rtol=1e-10, atol=1e-12, threshold=THRESHOLD)
    t_crisis = float(first.t_events[0][0])
    second = continue_in_compact_coordinates(first.y[:, -1], t_crisis, T_END, BASE)

    t = np.concatenate([first.t, second.t[1:]])
    omega = np.concatenate([first.y[0], second.y[0, 1:]])
    lam = np.concatenate([first.y[1], second.y[1, 1:]])
    d = np.concatenate([first.y[2], 1.0 / second.y[2, 1:]])
    kappa = investment(profit_share(first.y[0], first.y[2], BASE), BASE)

    fig, axes = new_figure(2, 2, width=7.4, height=5.4)
    panels = [
        (axes[0][0], omega, r"wage share $\omega$"),
        (axes[0][1], lam, r"employment rate $\lambda$"),
        (axes[1][0], d, r"debt ratio $d$, years"),
    ]
    for ax, values, label in panels:
        ax.semilogy(t, values)
        ax.axvline(t_crisis, color="0.5", linewidth=0.8, linestyle="dashed")
        ax.set_ylabel(label)
        ax.set_xlabel("t, years")
    axes[0][0].axhline(1.0, color="C3", linewidth=0.8)
    axes[1][1].plot(first.t, kappa)
    axes[1][1].set_ylabel(r"investment share $\kappa(\pi)$")
    axes[1][1].set_xlabel("t, years")
    save_figure(fig, "fig04_keen_crisis")

    dt = np.diff(first.t)
    above = first.y[0][:-1] > 1.0
    peak_omega = int(np.argmax(first.y[0]))
    peak_kappa = int(np.argmax(kappa))
    write_numbers(
        "fig04_keen_crisis",
        {
            "CrisisThreshold": tex_number(THRESHOLD, 3),
            "CrisisLambdaOneYear": tex_number(float(np.interp(1.0, first.t, first.y[1])), 4),
            "CrisisInitialPi": tex_number(float(profit_share(Y0[0], Y0[2], BASE)), 3),
            "CrisisInitialKappa": tex_number(float(kappa[0]), 2),
            "CrisisMaxKappa": tex_number(float(kappa[peak_kappa]), 2),
            "CrisisMaxKappaPi": tex_number(float(profit_share(first.y[0], first.y[2], BASE)[peak_kappa]), 3),
            "CrisisMaxKappaTime": tex_number(float(first.t[peak_kappa]), 2),
            "CrisisYearsWagesAboveOne": tex_number(float(dt[above].sum()), 2),
            "CrisisPeakOmega": tex_number(float(first.y[0][peak_omega]), 2),
            "CrisisPeakOmegaTime": tex_number(float(first.t[peak_omega]), 3),
            "CrisisHorizon": tex_number(T_END, 3),
            "CrisisFinalOmega": tex_number(float(second.y[0, -1]), 2),
            "CrisisFinalLambda": tex_number(float(second.y[1, -1]), 2),
            "CrisisFinalU": tex_number(float(second.y[2, -1]), 2),
        },
    )


if __name__ == "__main__":
    main()
