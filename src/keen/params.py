import math

from keen.schemas import KeenParams

BASE = KeenParams(
    alpha=0.025,
    beta=0.02,
    delta=0.01,
    nu=3.0,
    r=0.03,
    phi0=0.04 / (1 - 0.04**2),
    phi1=0.04**3 / (1 - 0.04**2),
    kappa0=-0.0065,
    kappa1=math.exp(-5),
    kappa2=20.0,
)
