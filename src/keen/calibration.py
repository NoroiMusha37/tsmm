import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from keen.params import BASE
from keen.schemas import AnnualSeries, KeenParams, MacroAverages, UkraineDiagnostics

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PHILLIPS_AT_ZERO = -0.04


def _annual_means(pairs: list[tuple[int, float]]) -> dict[int, float]:
    groups: dict[int, list[float]] = defaultdict(list)
    for year, value in pairs:
        groups[year].append(value)
    return {year: float(np.mean(values)) for year, values in groups.items()}


def read_fred(name: str, root: Path = DATA_DIR) -> dict[int, float]:
    with open(root / name, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]
    return _annual_means([(int(r[0][:4]), float(r[1])) for r in rows if r[1] not in ("", ".")])


def read_bis(name: str, root: Path = DATA_DIR) -> dict[int, float]:
    with open(root / name, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return _annual_means([(int(r["TIME_PERIOD"][:4]), float(r["OBS_VALUE"]) / 100.0) for r in rows if r["OBS_VALUE"]])


def read_pwt(country: str, root: Path = DATA_DIR, name: str = "pwt110_ukr_usa.csv") -> list[dict[str, str]]:
    with open(root / name, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["countrycode"] == country and r["rgdpna"]]


def us_series(root: Path = DATA_DIR) -> AnnualSeries:
    pwt = {int(r["year"]): r for r in read_pwt("USA", root)}
    unemployment = read_fred("fred_unrate.csv", root)
    yields = read_fred("fred_baa.csv", root)
    deflator = read_fred("fred_gdpdef.csv", root)
    debt = read_bis("bis_us_nfc_credit.csv", root)
    years = sorted(y for y in pwt if all(y in s for s in (unemployment, yields, debt)) and y in deflator and y - 1 in deflator)
    return AnnualSeries(
        year=years,
        omega=[float(pwt[y]["labsh"]) for y in years],
        lam=[1.0 - unemployment[y] / 100.0 for y in years],
        d=[debt[y] for y in years],
        r=[yields[y] / 100.0 - float(np.log(deflator[y] / deflator[y - 1])) for y in years],
        output=[float(pwt[y]["rgdpna"]) for y in years],
        employment=[float(pwt[y]["emp"]) for y in years],
        capital=[float(pwt[y]["rnna"]) for y in years],
        delta=[float(pwt[y]["delta"]) for y in years],
    )


def window_averages(series: AnnualSeries, start: int, end: int) -> MacroAverages:
    year = np.array(series.year)
    if year[0] > start - 1 or year[-1] < end or np.any(np.diff(year) != 1):
        raise ValueError("series must cover the window and the year before it without gaps")
    inside = (year >= start) & (year <= end)
    growth = inside[1:]
    lam = np.array(series.lam)
    output, employment = np.array(series.output), np.array(series.employment)
    return MacroAverages(
        start=start,
        end=end,
        alpha=float(np.diff(np.log(output / employment))[growth].mean()),
        beta=float(np.diff(np.log(employment / lam))[growth].mean()),
        delta=float(np.array(series.delta)[inside].mean()),
        nu=float((np.array(series.capital) / output)[inside].mean()),
        r=float(np.array(series.r)[inside].mean()),
        omega=float(np.array(series.omega)[inside].mean()),
        lam=float(lam[inside].mean()),
        d=float(np.array(series.d)[inside].mean()),
    )


def fitted_profit_share(avg: MacroAverages) -> float:
    """Profit share minimizing the relative misfit of the equilibrium wage share and debt to their averages."""
    growth = avg.alpha + avg.beta
    target = avg.nu * (growth + avg.delta)
    a0, a1 = 1.0 - avg.r * target / growth, avg.r / growth - 1.0
    b0, b1 = target / growth, -1.0 / growth
    numerator = (a0 - avg.omega) * a1 / avg.omega**2 + (b0 - avg.d) * b1 / avg.d**2
    return float(-numerator / (a1**2 / avg.omega**2 + b1**2 / avg.d**2))


def calibrate(avg: MacroAverages, shape: KeenParams = BASE) -> KeenParams:
    gap = (1.0 - avg.lam) ** 2
    phi1 = gap * (avg.alpha - PHILLIPS_AT_ZERO) / (1.0 - gap)
    target = avg.nu * (avg.alpha + avg.beta + avg.delta)
    pi = fitted_profit_share(avg)
    return shape.replace(
        alpha=avg.alpha,
        beta=avg.beta,
        delta=avg.delta,
        nu=avg.nu,
        r=avg.r,
        phi0=phi1 - PHILLIPS_AT_ZERO,
        phi1=phi1,
        kappa1=(target - shape.kappa0) * float(np.exp(-shape.kappa2 * pi)),
    )


def dominant_period(values: NDArray[np.float64], *, longest: float = 30.0) -> float:
    t = np.arange(values.size, dtype=float)
    residual = values - np.polyval(np.polyfit(t, values, 1), t)
    power = np.abs(np.fft.rfft(residual)) ** 2
    frequency = np.fft.rfftfreq(values.size)
    allowed = frequency >= 1.0 / longest
    return float(1.0 / frequency[allowed][np.argmax(power[allowed])])


def _relative_change(rows: list[dict[str, str]], key: str) -> float:
    return float(rows[-1][key]) / float(rows[0][key]) - 1.0


def ukraine_diagnostics(root: Path = DATA_DIR) -> UkraineDiagnostics:
    rows = read_pwt("UKR", root)
    year = np.array([int(r["year"]) for r in rows])
    labsh = np.array([float(r["labsh"]) for r in rows])
    changed = np.flatnonzero(labsh != labsh[-1])
    return UkraineDiagnostics(
        first_year=int(year[0]),
        last_year=int(year[-1]),
        labour_share_values=int(np.unique(labsh).size),
        labour_share_constant_from=int(year[changed[-1] + 1]) if changed.size else int(year[0]),
        irr_lower_bound_years=sum(r["i_irr"] == "Lower bound" for r in rows),
        output_change=_relative_change(rows, "rgdpna"),
        employment_change=_relative_change(rows, "emp"),
        capital_change=_relative_change(rows, "rnna"),
    )
