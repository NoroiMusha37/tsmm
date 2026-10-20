import math

from keen.equilibria import boundary_equilibria, goodwin_equilibrium, interior_equilibrium
from keen.params import BASE
from keen.results import tex_number, write_numbers
from keen.stability import (
    bad_equilibrium_eigenvalues,
    boundary_eigenvalues,
    characteristic_coefficients,
    goodwin_frequency,
    interior_eigenvalues,
    linearization_coefficients,
)


def main() -> None:
    eq = interior_equilibrium(BASE)
    c = linearization_coefficients(BASE)
    a1, a2, a3 = characteristic_coefficients(BASE)
    real_root, complex_root = interior_eigenvalues(BASE)[0].real, interior_eigenvalues(BASE)[-1]
    low_root, high_root = boundary_equilibria(BASE)
    low_eigs, high_eigs = boundary_eigenvalues(low_root, BASE), boundary_eigenvalues(high_root, BASE)
    bad = bad_equilibrium_eigenvalues(BASE)
    goodwin_omega, goodwin_lam = goodwin_equilibrium(BASE)
    frequency = goodwin_frequency(BASE)
    write_numbers(
        "tab02_equilibria",
        {
            "EqOmega": tex_number(eq.omega, 4),
            "EqLambda": tex_number(eq.lam, 4),
            "EqDebt": tex_number(eq.d, 4),
            "EqPi": tex_number(eq.pi, 4),
            "EqLeverage": tex_number(eq.d / BASE.nu, 3),
            "KappaPrimeBar": tex_number(c.kappa_prime, 3),
            "KZero": tex_number(c.k0, 4),
            "KOne": tex_number(c.k1, 4),
            "KTwo": tex_number(c.k2, 4),
            "StabilityProduct": tex_number(c.kappa_prime * (1.0 - eq.d / BASE.nu), 3),
            "AOne": tex_number(a1, 4),
            "ATwo": tex_number(a2, 4),
            "AThree": tex_number(a3, 4),
            "EigRealRoot": tex_number(real_root, 4),
            "EigComplexRe": tex_number(complex_root.real, 4),
            "EigComplexIm": tex_number(complex_root.imag, 4),
            "DampedPeriod": tex_number(2 * math.pi / complex_root.imag, 3),
            "HalfLife": tex_number(math.log(2) / -complex_root.real, 3),
            "BoundaryLow": tex_number(low_root, 7),
            "BoundaryHigh": tex_number(high_root, 6),
            "BoundaryLowEigNeg": tex_number(low_eigs[0], 4),
            "BoundaryLowEigMid": tex_number(low_eigs[1], 3),
            "BoundaryLowEigPos": tex_number(low_eigs[2], 4),
            "BoundaryHighEigNeg": tex_number(high_eigs[0], 3),
            "BoundaryHighEigMid": tex_number(high_eigs[1], 3),
            "BoundaryHighEigPos": tex_number(high_eigs[2], 3),
            "BadEigOmega": tex_number(bad[0], 3),
            "BadEigLambda": tex_number(bad[1], 4),
            "BadEigDebt": tex_number(bad[2], 4),
            "GoodwinOmega": tex_number(goodwin_omega, 3),
            "GoodwinLambda": tex_number(goodwin_lam, 4),
            "GoodwinFrequency": tex_number(frequency, 4),
            "GoodwinPeriod": tex_number(2 * math.pi / frequency, 3),
        },
    )


if __name__ == "__main__":
    main()
