import numpy as np
import pytest

from keen.derivatives import (
    goodwin_jacobian,
    investment_derivative,
    keen_jacobian,
    numerical_jacobian,
    phillips_derivative,
)
from keen.model import goodwin_rhs, investment, keen_rhs, phillips
from keen.params import BASE


@pytest.mark.parametrize("order", [1, 2, 3])
def test_phillips_derivatives(order: int) -> None:
    lam, h = 0.9, 1e-6

    def lower(x: float) -> float:
        return phillips(x, BASE) if order == 1 else phillips_derivative(x, BASE, order - 1)

    numeric = (lower(lam + h) - lower(lam - h)) / (2 * h)
    assert phillips_derivative(lam, BASE, order) == pytest.approx(numeric, rel=1e-6)


@pytest.mark.parametrize("order", [1, 2, 3])
def test_investment_derivatives(order: int) -> None:
    pi, h = 0.15, 1e-6

    def lower(x: float) -> float:
        return float(investment(x, BASE)) if order == 1 else investment_derivative(x, BASE, order - 1)

    numeric = (lower(pi + h) - lower(pi - h)) / (2 * h)
    assert investment_derivative(pi, BASE, order) == pytest.approx(numeric, rel=1e-6)


def test_keen_jacobian_matches_finite_differences() -> None:
    rng = np.random.default_rng(2)
    for y in rng.uniform([0.5, 0.5, -1.0], [1.2, 0.98, 5.0], size=(30, 3)):
        numeric = numerical_jacobian(lambda v: keen_rhs(0.0, v, BASE), y, h=1e-7)
        np.testing.assert_allclose(keen_jacobian(0.0, y, BASE), numeric, rtol=1e-5, atol=1e-7)


def test_goodwin_jacobian_matches_finite_differences() -> None:
    y = np.array([0.8, 0.95])
    numeric = numerical_jacobian(lambda v: goodwin_rhs(0.0, v, BASE), y, h=1e-7)
    np.testing.assert_allclose(goodwin_jacobian(0.0, y, BASE), numeric, rtol=1e-6, atol=1e-9)
