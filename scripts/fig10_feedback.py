import numpy as np

from keen.control.feedback import approximate_critical_gain, critical_gain, simulate_feedback
from keen.equilibria import employment_equilibrium, interior_equilibrium
from keen.params import BASE
from keen.plotting import new_figure, save_figure
from keen.results import tex_number, write_numbers
from keen.stability import oscillatory_shock_direction

UNSTABLE_KAPPA2 = 85.0
SHOCK = 0.01
MULTIPLES = (0.0, 2.0, 10.0)
BASE_GAIN = 0.2
CRISIS_START = (0.75, 0.70, 0.1)
T_END = 600.0


def main() -> None:
    unstable = BASE.replace(kappa2=UNSTABLE_KAPPA2)
    gain = critical_gain(unstable)
    y0 = np.array(interior_equilibrium(unstable).state) + SHOCK * oscillatory_shock_direction(unstable)
    runs = {m: simulate_feedback(y0, T_END, unstable, m * gain) for m in MULTIPLES}
    t_eval = np.linspace(0.0, T_END, 6001)
    rescued = simulate_feedback(CRISIS_START, T_END, BASE, BASE_GAIN, t_eval=t_eval)
    uncontrolled = simulate_feedback(CRISIS_START, T_END, BASE, 0.0)
    subsidy = -BASE_GAIN * (rescued.y[1] - employment_equilibrium(BASE))

    fig, axes = new_figure(1, 2, width=7.4, height=3.4)
    left, right = axes[0]
    for m, run in runs.items():
        left.semilogy(run.t, run.y[2], label=rf"$k = {m:g}\,k_{{crit}}$" if m else "$k = 0$")
    left.set_xlabel("t, years")
    left.set_ylabel(r"debt ratio $d$")
    left.set_title(rf"$\kappa_2 = {UNSTABLE_KAPPA2:g}$, shock {SHOCK:g}", fontsize=9)
    left.legend(fontsize=8)
    right.semilogy(uncontrolled.t, uncontrolled.y[2], color="C3", label="no policy")
    right.semilogy(rescued.t, rescued.y[2], color="C0", label=rf"$k = {BASE_GAIN:g}$")
    right.set_xlabel("t, years")
    right.set_ylabel(r"debt ratio $d$")
    right.set_title(r"base $\kappa_2$, start (0.75, 0.70, 0.1)", fontsize=9)
    right.legend(fontsize=8)
    save_figure(fig, "fig10_feedback")

    write_numbers(
        "fig10_feedback",
        {
            "UnstableKappaTwo": tex_number(UNSTABLE_KAPPA2, 2),
            "Shock": tex_number(SHOCK, 1),
            "CriticalGain": tex_number(gain, 3),
            "CriticalGainPrecise": tex_number(gain, 5),
            "CriticalGainApprox": tex_number(approximate_critical_gain(unstable), 5),
            "FeedbackCrisisNoPolicy": tex_number(float(runs[0.0].t_events[0][0]), 3),
            "FeedbackCrisisWeak": tex_number(float(runs[2.0].t_events[0][0]), 3),
            "BaseGain": tex_number(BASE_GAIN, 1),
            "BaseGainMaxSubsidy": tex_number(float(subsidy.max()), 2),
            "BaseGainMaxTax": tex_number(float(-subsidy.min()), 2),
            "BaseUncontrolledCrisis": tex_number(float(uncontrolled.t_events[0][0]), 3),
        },
    )


if __name__ == "__main__":
    main()
