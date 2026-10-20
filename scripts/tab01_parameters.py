from keen.params import BASE
from keen.results import tex_number, write_numbers
from keen.schemas import DimensionlessParams


def main() -> None:
    q = DimensionlessParams.from_params(BASE)
    write_numbers(
        "tab01_parameters",
        {
            "Alpha": tex_number(BASE.alpha, 2),
            "Beta": tex_number(BASE.beta, 1),
            "Delta": tex_number(BASE.delta, 1),
            "Nu": tex_number(BASE.nu, 1),
            "R": tex_number(BASE.r, 1),
            "Gamma": tex_number(BASE.gamma, 2),
            "PhiZero": tex_number(BASE.phi0, 6),
            "PhiOne": tex_number(BASE.phi1, 6),
            "KappaZero": tex_number(BASE.kappa0, 2),
            "KappaOne": tex_number(BASE.kappa1, 6),
            "KappaTwo": tex_number(BASE.kappa2, 2),
            "PhiOneBar": tex_number(q.phi1_bar, 4),
            "CBar": tex_number(q.c_bar, 4),
            "GammaBar": tex_number(q.gamma_bar, 3),
            "RBar": tex_number(q.r_bar, 1),
            "DeltaBar": tex_number(q.delta_bar, 1),
        },
    )


if __name__ == "__main__":
    main()
