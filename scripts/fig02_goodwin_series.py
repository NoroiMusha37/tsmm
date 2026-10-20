import numpy as np

from keen.equilibria import goodwin_equilibrium
from keen.model import goodwin_rhs
from keen.params import BASE
from keen.plotting import new_figure, save_figure
from keen.solvers.dopri5 import dopri5

Y0 = (0.8, 0.9)
T_END = 30.0


def main() -> None:
    omega_bar, lam_bar = goodwin_equilibrium(BASE)
    t = np.linspace(0.0, T_END, 1501)
    orbit = dopri5(goodwin_rhs, (0.0, T_END), Y0, args=(BASE,), rtol=1e-11, atol=1e-13, t_eval=t)

    fig, axes = new_figure(width=6.4, height=3.0)
    ax = axes[0][0]
    ax.plot(orbit.t, orbit.y[0], color="C0", label=r"wage share $\omega$")
    ax.plot(orbit.t, orbit.y[1], color="C3", label=r"employment rate $\lambda$")
    ax.axhline(omega_bar, color="C0", linewidth=0.8, linestyle="dashed")
    ax.axhline(lam_bar, color="C3", linewidth=0.8, linestyle="dashed")
    ax.set_xlabel("t, years")
    ax.legend(loc="lower right", fontsize=8)
    save_figure(fig, "fig02_goodwin_series")


if __name__ == "__main__":
    main()
