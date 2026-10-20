import numpy as np

from keen.equilibria import goodwin_equilibrium
from keen.model import goodwin_first_integral, goodwin_rhs
from keen.params import BASE
from keen.plotting import new_figure, save_figure
from keen.results import tex_number, write_numbers
from keen.solvers.dopri5 import dopri5
from keen.solvers.wrappers import make_event

Y0 = (0.8, 0.9)
T_END = 40.0


def main() -> None:
    omega_bar, lam_bar = goodwin_equilibrium(BASE)
    upward = make_event(lambda t, y, p: y[1] - lam_bar, direction=1.0)
    orbit = dopri5(goodwin_rhs, (0.0, T_END), Y0, args=(BASE,), rtol=1e-11, atol=1e-13, events=(upward,), max_step=0.05)
    period = float(np.diff(orbit.t_events[0]).mean())

    omega_lo, omega_hi = orbit.y[0].min(), orbit.y[0].max()
    lam_lo, lam_hi = orbit.y[1].min(), orbit.y[1].max()
    omega = np.linspace(omega_lo - 0.05, omega_hi + 0.05, 241)
    lam = np.linspace(lam_lo - 0.01, min(lam_hi + 0.004, 0.9995), 241)
    grid_omega, grid_lam = np.meshgrid(omega, lam)
    field = goodwin_rhs(0.0, np.array([grid_omega, grid_lam]), BASE)
    levels = goodwin_first_integral(grid_omega, grid_lam, BASE)
    v_orbit = goodwin_first_integral(*Y0, BASE)
    v_centre = goodwin_first_integral(omega_bar, lam_bar, BASE)

    fig, axes = new_figure(width=6.0, height=4.2)
    ax = axes[0][0]
    ax.streamplot(omega, lam, field[0], field[1], color="0.75", density=1.1, linewidth=0.6, arrowsize=0.8)
    ax.contour(grid_omega, grid_lam, levels, levels=v_centre + (v_orbit - v_centre) * np.array([0.1, 0.3, 0.6]),
               colors="0.45", linewidths=0.7, linestyles="dotted")
    ax.plot(orbit.y[0], orbit.y[1], color="C0", linewidth=1.6, label="orbit from (0.8, 0.9)")
    ax.axvline(omega_bar, color="C1", linewidth=1.2, label=r"$\dot\lambda = 0$: $\omega = \bar\omega$")
    ax.axhline(lam_bar, color="C2", linewidth=1.2, label=r"$\dot\omega = 0$: $\lambda = \bar\lambda$")
    ax.plot(omega_bar, lam_bar, "ko", markersize=4)
    ax.set_xlim(omega[0], omega[-1])
    ax.set_ylim(lam[0], lam[-1])
    ax.set_xlabel(r"wage share $\omega$")
    ax.set_ylabel(r"employment rate $\lambda$")
    ax.legend(loc="lower left", fontsize=8)
    save_figure(fig, "fig01_goodwin_portrait")

    write_numbers(
        "fig01_goodwin_portrait",
        {
            "GoodwinOrbitPeriod": tex_number(period, 3),
            "GoodwinOrbitOmegaMin": tex_number(omega_lo, 3),
            "GoodwinOrbitOmegaMax": tex_number(omega_hi, 3),
            "GoodwinOrbitLambdaMin": tex_number(lam_lo, 3),
            "GoodwinOrbitLambdaMax": tex_number(lam_hi, 4),
        },
    )


if __name__ == "__main__":
    main()
