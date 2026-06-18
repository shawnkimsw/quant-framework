from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, final

import pandas as pd


class BaseModule(ABC):
    def __init__(self, name: str, warmup: int = 0, **params: Any) -> None:
        if warmup < 0:
            raise ValueError("warmup must be non-negative")
        self.name = name
        self.warmup = warmup
        self.params = params

    @property
    def total_warmup(self) -> int:
        return self.warmup

    @abstractmethod
    def compute(self, data: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
        ...

    @final
    def run(self, data: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
        if len(data) < self.total_warmup:
            raise ValueError(
                f"'{self.name}' requires {self.total_warmup} warmup bars, "
                f"got {len(data)}"
            )
        result = self.compute(data, **kwargs)
        if not isinstance(result, pd.DataFrame):
            raise TypeError(
                f"'{self.name}'.compute must return a DataFrame, "
                f"got {type(result).__name__}"
            )
        return result
