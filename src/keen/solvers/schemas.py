from collections.abc import Callable
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict


class Event(Protocol):
    terminal: bool
    direction: float

    def __call__(self, t: float, y: NDArray[np.float64], *args: object) -> float: ...


type Rhs = Callable[..., NDArray[np.float64]]


class IntegrationResult(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    t: NDArray[np.float64]
    y: NDArray[np.float64]
    t_events: list[NDArray[np.float64]]
    y_events: list[NDArray[np.float64]]
    status: int
    message: str
    nfev: int
    nsteps: int | None
    nrejected: int | None

    @property
    def success(self) -> bool:
        return self.status >= 0
