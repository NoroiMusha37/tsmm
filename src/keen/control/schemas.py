from typing import Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from keen.schemas import KeenParams


class OptimalControlProblem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    params: KeenParams
    horizon: float = Field(default=50.0, gt=0)
    rho: float = Field(default=0.03, ge=0)
    debt_weight: float = Field(default=0.1, ge=0)
    control_weight: float = Field(default=10.0, gt=0)
    terminal_weight: float = Field(default=1.0, ge=0)
    j_max: float = Field(default=0.3, gt=0)
    x0: tuple[float, float, float] = (0.9, 0.9, 3.0)
    target: tuple[float, float] | None = None

    def replace(self, **changes: object) -> Self:
        return self.model_validate(self.model_dump() | changes)


class OptimalSolution(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    t: NDArray[np.float64]
    state: NDArray[np.float64]
    costate: NDArray[np.float64]
    control: NDArray[np.float64]
    cost: float
    iterations: int


class Sensitivity(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    cost: float
    relief: float
