import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider

from keen.control.feedback import simulate_feedback
from keen.params import BASE
from keen.solvers.schemas import IntegrationResult
from keen.solvers.wrappers import crisis_time

OMEGA0, LAMBDA0 = 0.9, 0.9
T_END = 300.0
T_EVAL = np.linspace(0.0, T_END, 1501)


def compute(d0: float, kappa2: float, gain: float) -> IntegrationResult:
    p = BASE.replace(kappa2=kappa2)
    return simulate_feedback(
        [OMEGA0, LAMBDA0, d0], T_END, p, gain, method="DOPRI5", rtol=1e-6, atol=1e-8, t_eval=T_EVAL
    )


def describe(result: IntegrationResult) -> str:
    t_crisis = crisis_time(result)
    if t_crisis is not None:
        return f"debt crisis at t = {t_crisis:.1f} years"
    return "economy converges to the good equilibrium"


def main() -> None:
    fig = plt.figure(figsize=(11, 6))
    series = fig.add_axes((0.07, 0.32, 0.42, 0.58))
    phase = fig.add_axes((0.64, 0.32, 0.33, 0.58))
    debt_axis = series.twinx()
    sliders = {
        "d0": Slider(fig.add_axes((0.3, 0.17, 0.55, 0.03)), r"initial debt $d_0$", 0.0, 5.0, valinit=2.5),
        "kappa2": Slider(fig.add_axes((0.3, 0.11, 0.55, 0.03)), r"investment sensitivity $\kappa_2$", 10.0, 100.0, valinit=20.0),
        "gain": Slider(fig.add_axes((0.3, 0.05, 0.55, 0.03)), r"feedback gain $k$", 0.0, 0.5, valinit=0.0),
    }

    def update(_: float | None = None) -> None:
        for ax in (series, debt_axis, phase):
            ax.clear()
        try:
            result = compute(sliders["d0"].val, sliders["kappa2"].val, sliders["gain"].val)
        except (ValueError, RuntimeError) as error:
            series.set_title(str(error), color="C3")
            fig.canvas.draw_idle()
            return
        omega, lam, d = result.y
        series.plot(result.t, omega, label=r"wage share $\omega$")
        series.plot(result.t, lam, label=r"employment $\lambda$")
        series.set_xlim(0.0, T_END)
        series.set_ylim(0.0, 1.5)
        series.set_xlabel("t, years")
        series.legend(loc="upper left")
        debt_axis.semilogy(result.t, d, color="C3")
        debt_axis.yaxis.tick_right()
        debt_axis.yaxis.set_label_position("right")
        debt_axis.set_ylabel(r"debt ratio $d$", color="C3")
        phase.plot(omega, d, color="C3" if result.status == 1 else "C0")
        phase.plot(omega[0], d[0], "o", color="C2")
        phase.set_xlabel(r"wage share $\omega$")
        phase.set_ylabel(r"debt ratio $d$")
        series.set_title(describe(result), color="C3" if result.status == 1 else "C0")
        fig.canvas.draw_idle()

    for slider in sliders.values():
        slider.on_changed(update)
    update()
    plt.show()


if __name__ == "__main__":
    main()
