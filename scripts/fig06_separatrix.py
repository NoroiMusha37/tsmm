import numpy as np

from keen.equilibria import interior_equilibrium
from keen.params import BASE
from keen.phase import basin_boundary_debt, find_periodic_orbit, orbit_path, stable_manifold
from keen.plotting import new_figure, save_figure
from keen.results import tex_number, write_numbers
from keen.solvers.wrappers import crisis_time, simulate_keen

CYCLE_GUESS = (0.68678, 2.0612)
START = (0.9, 0.9)
BRACKET = (2.9, 3.0)
SIDE_OFFSET = 1e-4
WINDOW = {"omega": (0.6, 1.1), "d": (0.0, 3.2)}


def main() -> None:
    eq = interior_equilibrium(BASE)
    orbit = find_periodic_orbit(CYCLE_GUESS, BASE)
    cycle = orbit_path(orbit, BASE)
    manifold = stable_manifold(orbit, BASE, seeds=24, offset=1e-3, t_back=110.0)
    boundary = basin_boundary_debt(*START, BASE, *BRACKET, tol=1e-6)
    inside = simulate_keen([*START, boundary - SIDE_OFFSET], 400.0, BASE, method="DOPRI5")
    outside = simulate_keen([*START, boundary + SIDE_OFFSET], 400.0, BASE, method="DOPRI5")

    fig, axes = new_figure(1, 2, width=7.6, height=3.8)
    left = axes[0][0]
    left.semilogy(inside.t, inside.y[2], color="C0", linewidth=0.8, label=r"$d_0 = d_0^* - 10^{-4}$")
    left.semilogy(outside.t, outside.y[2], color="C3", linewidth=0.8, label=r"$d_0 = d_0^* + 10^{-4}$")
    left.axhspan(*orbit.d_range, color="0.85", label="debt range of the saddle cycle")
    left.set_xlabel("t, years")
    left.set_ylabel(r"debt ratio $d$")
    left.legend(fontsize=7, loc="upper left")

    axes[0][1].remove()
    right = fig.add_subplot(1, 2, 2, projection="3d")
    for curve in manifold:
        mask = (curve[2] > WINDOW["d"][0]) & (curve[2] < WINDOW["d"][1]) & (curve[0] > WINDOW["omega"][0]) & (curve[0] < WINDOW["omega"][1])
        right.plot(curve[0][mask], curve[1][mask], curve[2][mask], color="0.6", linewidth=0.5)
    right.plot(cycle.y[0], cycle.y[1], cycle.y[2], color="k", linewidth=1.8)
    right.plot([eq.omega], [eq.lam], [eq.d], "ko", markersize=4)
    right.set_xlabel(r"$\omega$")
    right.set_ylabel(r"$\lambda$")
    right.set_zlabel(r"$d$")
    right.set_xlim(*WINDOW["omega"])
    right.set_zlim(0.0, WINDOW["d"][1])
    right.view_init(elev=20, azim=-60)
    save_figure(fig, "fig06_separatrix")

    write_numbers(
        "fig06_separatrix",
        {
            "CyclePeriod": tex_number(orbit.period, 4),
            "CycleOmegaMin": tex_number(orbit.omega_range[0], 3),
            "CycleOmegaMax": tex_number(orbit.omega_range[1], 4),
            "CycleLambdaMin": tex_number(orbit.lam_range[0], 3),
            "CycleLambdaMax": tex_number(orbit.lam_range[1], 3),
            "CycleDebtMin": tex_number(orbit.d_range[0], 3),
            "CycleDebtMax": tex_number(orbit.d_range[1], 3),
            "CycleUnstableMultiplier": tex_number(orbit.multipliers[0], 5),
            "CycleStableMultiplier": tex_number(orbit.multipliers[1], 3),
            "CycleUnstableExponent": tex_number(np.log(orbit.multipliers[0]) / orbit.period, 3),
            "BasinBoundaryDebt": tex_number(boundary, 6),
            "OutsideCrisisTime": tex_number(float(crisis_time(outside)), 3),
        },
    )


if __name__ == "__main__":
    main()
