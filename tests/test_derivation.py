import sympy as sp

w, a, N, K, D = sp.symbols("w a N K D", positive=True)
alpha, beta, delta, nu, r = sp.symbols("alpha beta delta nu r", positive=True)
Phi = sp.Function("Phi")
kappa = sp.Function("kappa")

Y = K / nu
L = Y / a
omega = w * L / Y
lam = L / N
d = D / Y
Pi = Y - w * L - r * D
pi = Pi / Y
gamma = alpha + beta + delta


def time_derivative(expr: sp.Expr, rates: dict[sp.Symbol, sp.Expr]) -> sp.Expr:
    return sum(sp.diff(expr, state) * rate for state, rate in rates.items())


def rates(investment: sp.Expr, debt_rate: sp.Expr) -> dict[sp.Symbol, sp.Expr]:
    return {
        w: w * Phi(lam),
        a: alpha * a,
        N: beta * N,
        K: investment - delta * K,
        D: debt_rate,
    }


def test_keen_derivation() -> None:
    investment = kappa(pi) * Y
    keen = rates(investment, investment - Pi)
    assert sp.simplify(time_derivative(omega, keen) - omega * (Phi(lam) - alpha)) == 0
    assert sp.simplify(time_derivative(lam, keen) - lam * (kappa(pi) / nu - gamma)) == 0
    assert sp.simplify(time_derivative(d, keen) - (kappa(pi) * (1 - d / nu) - pi + delta * d)) == 0
    assert sp.simplify(time_derivative(d, keen) - (d * (r - kappa(pi) / nu + delta) + kappa(pi) - (1 - omega))) == 0


def test_goodwin_is_keen_without_debt() -> None:
    goodwin = rates(Pi.subs(D, 0), sp.Integer(0))
    lam_dot = time_derivative(lam, goodwin).subs(D, 0)
    assert sp.simplify(lam_dot - lam * ((1 - omega) / nu - gamma)) == 0
    assert sp.simplify(time_derivative(omega, goodwin) - omega * (Phi(lam) - alpha)) == 0


def test_dimensionless_rescaling() -> None:
    omega_, lam_, x, phi0, phi1, k = sp.symbols("omega lambda x phi0 phi1 k")
    d_ = nu * x
    pi_ = 1 - omega_ - r * d_
    keen_rhs = sp.Matrix(
        [
            omega_ * (phi1 / (1 - lam_) ** 2 - phi0 - alpha),
            lam_ * (k / nu - gamma),
            k * (1 - d_ / nu) - pi_ + delta * d_,
        ]
    )
    dimensionless_rhs = sp.Matrix(
        [
            omega_ * (nu * phi1 / (1 - lam_) ** 2 - nu * (phi0 + alpha)),
            lam_ * (k - nu * gamma),
            x * (r * nu + delta * nu - k) + k - (1 - omega_),
        ]
    )
    scaled = sp.Matrix([nu * keen_rhs[0], nu * keen_rhs[1], keen_rhs[2]])
    assert sp.simplify(scaled - dimensionless_rhs) == sp.zeros(3, 1)
