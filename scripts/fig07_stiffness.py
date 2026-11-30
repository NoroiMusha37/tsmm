import math

import numpy as np
from scipy.integrate import odeint

from keen.derivatives import keen_jacobian
from keen.model import keen_rhs
from keen.params import BASE
from keen.plotting import new_figure, save_figure
from keen.results import tex_number, write_numbers
from keen.solvers.wrappers import simulate_keen

Y0 = [0.75, 0.70, 0.1]
T_END = 300.0
METHODS = ("DOPRI5", "Radau", "BDF", "LSODA")
TOLERANCES = np.logspace(-6, -11, 6)


def crisis_time(method: str, rtol: float) -> tuple[float, int]:
    result = simulate_keen(Y0, T_END, BASE, method=method, rtol=rtol, atol=rtol * 1e-2)
    return float(result.t_events[0][0]), result.nfev


def lsoda_adams_time_share(rtol: float, t_end: float) -> float:
    t = np.linspace(0.0, t_end, 4001)
    _, info = odeint(
        keen_rhs, Y0, t, args=(BASE,), Dfun=keen_jacobian, tfirst=True, rtol=rtol, atol=rtol * 1e-2, mxstep=10000, full_output=True
    )
    if info["message"] != "Integration successful.":
        raise RuntimeError(info["message"])
    return float(np.mean(info["mused"] == 1))


def main() -> None:
    reference, _ = crisis_time("Radau", 1e-13)
    work = {m: [crisis_time(m, tol) for tol in TOLERANCES] for m in METHODS}

    adams_share = min(lsoda_adams_time_share(tol, reference) for tol in TOLERANCES)

    path = simulate_keen(Y0, T_END, BASE, rtol=1e-10, atol=1e-12, t_eval=np.linspace(0.0, reference, 4001))
    spectra = np.array([np.linalg.eigvals(keen_jacobian(0.0, y, BASE)) for y in path.y.T])
    max_real = np.abs(spectra.real).max(axis=1)
    max_imag = np.abs(spectra.imag).max(axis=1)

    fig, axes = new_figure(1, 2, width=7.2)
    left, right = axes[0]
    for method, points in work.items():
        errors = [max(abs(t - reference), 1e-12) for t, _ in points]
        left.loglog([n for _, n in points], errors, "o-", label=method, markersize=4)
    left.set_xlabel("RHS evaluations")
    left.set_ylabel(r"error in crisis time $|t_c - t_c^{\mathrm{ref}}|$")
    left.legend()
    right.semilogy(path.t, max_real, label=r"$\max|\mathrm{Re}\,\mu|$")
    right.semilogy(path.t, np.maximum(max_imag, 1e-6), label=r"$\max|\mathrm{Im}\,\mu|$")
    right.set_xlabel("t, years")
    right.set_ylabel("Jacobian eigenvalues")
    right.set_ylim(1e-3, None)
    right.legend(loc="center left")
    save_figure(fig, "fig07_stiffness")

    peak = int(np.argmax(max_real))
    write_numbers(
        "fig07_stiffness",
        {
            "CrisisTime": tex_number(reference, 4),
            "LsodaAdamsShare": str(math.floor(100.0 * adams_share)),
            "PathMaxReal": tex_number(max_real[peak], 2),
            "PathMaxRealTime": tex_number(path.t[peak], 3),
            "PathMaxImag": tex_number(max_imag.max(), 2),
        },
    )


if __name__ == "__main__":
    main()
