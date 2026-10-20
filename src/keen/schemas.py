from typing import Self

from pydantic import BaseModel, ConfigDict, Field


class KeenParams(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    alpha: float
    beta: float
    delta: float
    nu: float = Field(gt=0)
    r: float
    phi0: float
    phi1: float = Field(gt=0)
    kappa0: float
    kappa1: float = Field(gt=0)
    kappa2: float = Field(gt=0)

    @property
    def gamma(self) -> float:
        return self.alpha + self.beta + self.delta

    def replace(self, **changes: float) -> Self:
        return self.model_validate(self.model_dump() | changes)


class DimensionlessParams(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    phi1_bar: float = Field(gt=0)
    c_bar: float
    gamma_bar: float
    r_bar: float
    delta_bar: float
    kappa0: float
    kappa1: float = Field(gt=0)
    kappa2: float = Field(gt=0)

    @classmethod
    def from_params(cls, p: KeenParams) -> Self:
        return cls(
            phi1_bar=p.nu * p.phi1,
            c_bar=p.nu * (p.phi0 + p.alpha),
            gamma_bar=p.nu * p.gamma,
            r_bar=p.nu * p.r,
            delta_bar=p.nu * p.delta,
            kappa0=p.kappa0,
            kappa1=p.kappa1,
            kappa2=p.kappa2,
        )


class InteriorEquilibrium(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    omega: float
    lam: float
    d: float
    pi: float

    @property
    def state(self) -> tuple[float, float, float]:
        return self.omega, self.lam, self.d


class LinearizationCoefficients(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    k0: float
    k1: float
    k2: float
    kappa_prime: float
