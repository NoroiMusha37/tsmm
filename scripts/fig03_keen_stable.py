import numpy as np

from keen.equilibria import interior_equilibrium
from keen.model import profit_share
from keen.params import BASE
from keen.plotting import new_figure, save_figure
from keen.results import tex_number, write_numbers
from keen.solvers.wrappers import simulate_keen

Y0 = (0.75, 0.75, 0.1)
T_END = 300.0
T_SHOW = 120.0


def main() -> None:
    eq = interior_equilibrium(BASE)
    t = np.linspace(0.0, T_END, 6001)
    path = simulate_keen(Y0, T_END, BASE, method="DOPRI5", rtol=1e-10, atol=1e-12, t_eval=t)
    omega, lam, d = path.y
    shown = path.t <= T_SHOW

    fig, axes = new_figure(1, 2, width=7.4, height=3.4)
    left = axes[0][0]
    left.plot(path.t[shown], omega[shown], label=r"$\omega$")
    left.plot(path.t[shown], lam[shown], label=r"$\lambda$")
    left.plot(path.t[shown], profit_share(omega, d, BASE)[shown], label=r"$\pi$")
    left.set_xlabel("t, years")
    left.set_ylabel("shares")
    debt_axis = left.twinx()
    debt_axis.plot(path.t[shown], d[shown], color="C3", label=r"$d$ (right axis)")
    debt_axis.set_ylabel(r"debt ratio $d$, years")
    debt_axis.grid(False)
    lines = left.get_lines() + debt_axis.get_lines()
    left.legend(lines, [line.get_label() for line in lines], loc="center right", fontsize=8)

    axes[0][1].remove()
    right = fig.add_subplot(1, 2, 2, projection="3d")
    right.plot(omega, lam, d, linewidth=0.8)
    right.plot([Y0[0]], [Y0[1]], [Y0[2]], "o", color="C2", markersize=4)
    right.plot([eq.omega], [eq.lam], [eq.d], "ko", markersize=4)
    right.set_xlabel(r"$\omega$")
    right.set_ylabel(r"$\lambda$")
    right.set_zlabel(r"$d$")
    right.view_init(elev=20, azim=-60)
    save_figure(fig, "fig03_keen_stable")

    upward = np.flatnonzero((lam[:-1] < eq.lam) & (lam[1:] >= eq.lam))
    early_period = float(np.diff(path.t[upward[:6]]).mean())
    distance = np.linalg.norm(path.y - np.array(eq.state)[:, None], axis=0)
    if distance[-1] > 0.01 or upward.size < 2:
        raise RuntimeError("trajectory did not settle near the equilibrium")
    settled = float(path.t[np.flatnonzero(distance > 0.01)[-1] + 1])
    write_numbers(
        "fig03_keen_stable",
        {
            "StableEarlyPeriod": tex_number(early_period, 2),
            "StableSettleTime": tex_number(settled, 3),
            "StableMaxDebt": tex_number(d.max(), 3),
            "StableMaxDebtTime": tex_number(path.t[np.argmax(d)], 2),
            "StableFinalDistance": tex_number(float(np.linalg.norm(path.y[:, -1] - np.array(eq.state))), 1),
            "StableHorizon": tex_number(T_END, 3),
        },
    )


if __name__ == "__main__":
    main()
