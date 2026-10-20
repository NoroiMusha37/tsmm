import numpy as np

from keen.bifurcation import brute_force_diagram
from keen.continuation import cycle_branch, equilibrium_branch, locate_hopf
from keen.equilibria import interior_equilibrium
from keen.params import BASE
from keen.plotting import new_figure, save_figure
from keen.results import tex_number, write_numbers
from keen.stability import hopf_kappa2

KAPPA2_RANGE = (5.0, 120.0)
CYCLE_GUESS = (0.68678, 2.0612)
CYCLE_KAPPA2 = [*np.arange(20.0, 76.0, 2.0), *np.arange(76.0, 81.51, 0.5)]
SAMPLES = sorted({*np.arange(5.0, 121.0, 5.0), *np.arange(76.0, 90.1, 1.0)})
NAMES = {30.0: "Thirty", 40.0: "Forty", 60.0: "Sixty", 80.0: "Eighty", 81.5: "EightyOneHalf"}


def main() -> None:
    start = BASE.replace(kappa2=KAPPA2_RANGE[0])
    branch = equilibrium_branch(start, np.array(interior_equilibrium(start).state), KAPPA2_RANGE[1])
    hopf = locate_hopf(branch, BASE)
    cycles = cycle_branch(BASE, np.array(CYCLE_GUESS), CYCLE_KAPPA2)
    diagram = brute_force_diagram(BASE, SAMPLES)

    fig, axes = new_figure(width=6.6, height=4.0)
    ax = axes[0][0]
    stable = branch[:, 3] <= hopf
    ax.plot(branch[stable, 3], branch[stable, 0], color="k", linewidth=1.6, label=r"$E_1$ stable")
    ax.plot(branch[~stable, 3], branch[~stable, 0], color="k", linewidth=1.2, linestyle="dashed", label=r"$E_1$ unstable")
    kappa2 = [o.kappa2 for o in cycles]
    ax.plot(kappa2, [o.omega_range[1] for o in cycles], color="C3", linestyle="dashed", label="saddle cycle, max/min $\\omega$")
    ax.plot(kappa2, [o.omega_range[0] for o in cycles], color="C3", linestyle="dashed")
    regimes = {"decaying": ("C0", "o"), "growing": ("C1", "^"), "sustained": ("C2", "s")}
    for regime, (color, marker) in regimes.items():
        points = [(s.kappa2, value) for s in diagram if s.regime == regime for value in (s.maxima[-1:] + s.minima[-1:])]
        if points:
            ax.scatter(*zip(*points), s=10, color=color, marker=marker, zorder=3, label=f"simulation: {regime}")
    ax.axvspan(min(s.kappa2 for s in diagram if s.regime == "crisis"), KAPPA2_RANGE[1], color="C3", alpha=0.08, label="simulation: crisis")
    ax.plot(hopf, interior_equilibrium(BASE.replace(kappa2=hopf)).omega, "*", color="C3", markersize=10, label="Hopf point")
    ax.set_xlim(*KAPPA2_RANGE)
    ax.set_ylim(0.6, 1.1)
    ax.set_xlabel(r"investment sensitivity $\kappa_2$")
    ax.set_ylabel(r"wage share $\omega$")
    ax.legend(fontsize=7, loc="lower right")
    save_figure(fig, "fig08_bifurcation")

    values = {
        "ContinuationHopf": tex_number(hopf, 6),
        "ContinuationHopfError": tex_number(abs(hopf - hopf_kappa2(BASE)), 1),
        "ContinuationSteps": str(branch.shape[0] - 1),
        "FirstCrisisSample": tex_number(min(s.kappa2 for s in diagram if s.regime == "crisis"), 2),
        "SustainedSamples": str(sum(s.regime == "sustained" for s in diagram)),
        "DiagramSamples": str(len(diagram)),
    }
    for orbit in cycles:
        if orbit.kappa2 in NAMES:
            name = NAMES[orbit.kappa2]
            values[f"Cycle{name}Period"] = tex_number(orbit.period, 4)
            values[f"Cycle{name}MultUp"] = tex_number(orbit.multipliers[0], 5)
            values[f"Cycle{name}MultDown"] = tex_number(orbit.multipliers[1], 3)
            values[f"Cycle{name}OmegaMin"] = tex_number(orbit.omega_range[0], 4)
            values[f"Cycle{name}OmegaMax"] = tex_number(orbit.omega_range[1], 4)
    write_numbers("fig08_bifurcation", values)


if __name__ == "__main__":
    main()
