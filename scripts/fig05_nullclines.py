import numpy as np

from keen.equilibria import interior_equilibrium
from keen.model import debt_rate
from keen.params import BASE
from keen.phase import zero_level_curves
from keen.plotting import new_figure, save_figure
from keen.solvers.wrappers import simulate_keen

OMEGA = np.linspace(0.55, 1.25, 701)
DEBT = np.linspace(-0.5, 4.0, 901)
LAMBDA = (0.70, 1.0)


def main() -> None:
    eq = interior_equilibrium(BASE)
    grid_omega, grid_debt = np.meshgrid(OMEGA, DEBT)
    debt_curves = zero_level_curves(OMEGA, DEBT, debt_rate(grid_omega, grid_debt, BASE))
    employment_line = (1.0 - eq.pi - BASE.r * DEBT, DEBT)
    stable = simulate_keen((0.75, 0.75, 0.1), 300.0, BASE, method="DOPRI5", t_eval=np.linspace(0.0, 300.0, 6001))
    crisis = simulate_keen((0.75, 0.70, 0.1), 300.0, BASE, method="DOPRI5", t_eval=np.linspace(0.0, 85.0, 4001))

    fig, axes = new_figure(1, 2, width=7.6, height=3.8)
    left = axes[0][0]
    for i, curve in enumerate(debt_curves):
        left.plot(curve[:, 0], curve[:, 1], color="C1", linewidth=1.4, label=r"$\dot d = 0$" if i == 0 else None)
    left.plot(*employment_line, color="C2", linewidth=1.4, label=r"$\dot\lambda = 0$: $\omega + rd = 1 - \bar\pi$")
    left.plot(stable.y[0], stable.y[2], color="C0", linewidth=0.6, alpha=0.8, label="(0.75, 0.75, 0.1)")
    left.plot(crisis.y[0], crisis.y[2], color="C3", linewidth=0.6, alpha=0.8, label="(0.75, 0.70, 0.1), t < 85")
    left.plot(eq.omega, eq.d, "ko", markersize=4)
    left.set_xlim(OMEGA[0], OMEGA[-1])
    left.set_ylim(DEBT[0], DEBT[-1])
    left.set_xlabel(r"wage share $\omega$")
    left.set_ylabel(r"debt ratio $d$")
    left.legend(fontsize=7, loc="upper right")

    axes[0][1].remove()
    right = fig.add_subplot(1, 2, 2, projection="3d")
    lam = np.linspace(*LAMBDA, 2)
    plane_omega, plane_debt = np.meshgrid(OMEGA[::50], DEBT[::90])
    right.plot_surface(plane_omega, np.full_like(plane_omega, eq.lam), plane_debt, color="C0", alpha=0.25)
    line_debt, line_lam = np.meshgrid(DEBT[::90], lam)
    right.plot_surface(1.0 - eq.pi - BASE.r * line_debt, line_lam, line_debt, color="C2", alpha=0.25)
    for curve in debt_curves:
        omega_c, lam_c = np.meshgrid(curve[::20, 0], lam)
        right.plot_surface(omega_c, lam_c, np.meshgrid(curve[::20, 1], lam)[0], color="C1", alpha=0.35)
    right.plot(stable.y[0], stable.y[1], stable.y[2], color="k", linewidth=0.5)
    right.plot([eq.omega], [eq.lam], [eq.d], "ko", markersize=4)
    right.set_xlabel(r"$\omega$")
    right.set_ylabel(r"$\lambda$")
    right.set_zlabel(r"$d$")
    right.set_ylim(*LAMBDA)
    right.view_init(elev=22, azim=-55)
    save_figure(fig, "fig05_nullclines")


if __name__ == "__main__":
    main()
