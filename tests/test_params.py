import pytest
from pydantic import ValidationError

from keen.params import BASE


def test_base_values() -> None:
    assert BASE.phi0 == pytest.approx(0.0400641, abs=1e-7)
    assert BASE.phi1 == pytest.approx(6.41026e-5, rel=1e-6)
    assert BASE.kappa1 == pytest.approx(0.00673795, rel=1e-6)
    assert BASE.gamma == pytest.approx(0.055)


def test_phillips_anchors() -> None:
    def phillips(lam: float) -> float:
        return BASE.phi1 / (1 - lam) ** 2 - BASE.phi0

    assert phillips(0.0) == pytest.approx(-0.04, abs=1e-15)
    assert phillips(0.96) == pytest.approx(0.0, abs=1e-15)


def test_params_are_frozen() -> None:
    with pytest.raises(ValidationError):
        BASE.r = 0.05


def test_replace_validates() -> None:
    with pytest.raises(ValidationError):
        BASE.replace(nu=0.0)
    with pytest.raises(ValidationError):
        BASE.replace(unknown=1.0)


def test_replace_keeps_base() -> None:
    changed = BASE.replace(kappa2=80.0)
    assert changed.kappa2 == 80.0
    assert BASE.kappa2 == 20.0
    assert changed.gamma == BASE.gamma
