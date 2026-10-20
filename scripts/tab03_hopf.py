import math

import numpy as np

from keen.equilibria import interior_equilibrium
from keen.params import BASE
from keen.results import tex_number, write_numbers
from keen.solvers.wrappers import crisis_time, simulate_keen
from keen.stability import (
    hopf_kappa2,
    hopf_transversality,
    interior_eigenvalues,
    keen_first_lyapunov_coefficient,
    oscillatory_shock_direction,
)

SHOCKS = {"SevenEight": (78.0, 0.01, 0.03), "EightOne": (81.0, 0.003, 0.01), "EightFive": (85.0, 0.001, 0.01)}
HORIZON = 1500.0
SIGNS = {"Plus": 1.0, "Minus": -1.0}
SIZES = ("Small", "Large")


def outcome(kappa2: float, amplitude: float) -> str:
    p = BASE.replace(kappa2=kappa2)
    y0 = np.array(interior_equilibrium(p).state) + amplitude * oscillatory_shock_direction(p)
    t_crisis = crisis_time(simulate_keen(y0, HORIZON, p, method="DOPRI5", rtol=1e-9, atol=1e-11))
    return r"\text{---}" if t_crisis is None else tex_number(t_crisis, 3)


def main() -> None:
    kappa2 = hopf_kappa2(BASE)
    at_hopf = BASE.replace(kappa2=kappa2)
    eq = interior_equilibrium(at_hopf)
    eigenvalues = interior_eigenvalues(at_hopf)
    omega0 = eigenvalues[-1].imag
    values = {
        "HopfKappaTwo": tex_number(kappa2, 6),
        "HopfOmega": tex_number(eq.omega, 4),
        "HopfDebt": tex_number(eq.d, 4),
        "HopfPi": tex_number(eq.pi, 3),
        "HopfLeverage": tex_number(eq.d / BASE.nu, 3),
        "HopfFrequency": tex_number(omega0, 4),
        "HopfPeriod": tex_number(2 * math.pi / omega0, 3),
        "HopfRealRoot": tex_number(eigenvalues[0].real, 2),
        "HopfTransversality": tex_number(hopf_transversality(BASE), 3),
        "FirstLyapunov": tex_number(keen_first_lyapunov_coefficient(BASE), 4),
        "ShockHorizon": tex_number(HORIZON, 4),
    }
    for name, (k2, small, large) in SHOCKS.items():
        values[f"Shock{name}Kappa"] = tex_number(k2, 2)
        for size, amplitude in zip(SIZES, (small, large)):
            values[f"Shock{name}{size}"] = tex_number(amplitude, 1)
            for sign_name, sign in SIGNS.items():
                values[f"Shock{name}{size}{sign_name}"] = outcome(k2, sign * amplitude)
    write_numbers("tab03_hopf", values)


if __name__ == "__main__":
    main()
