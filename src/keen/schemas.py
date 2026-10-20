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
