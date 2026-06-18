from __future__ import annotations

from abc import abstractmethod
from typing import Any, final

import pandas as pd

from qf.core.base import BaseModule


class BasePortfolio(BaseModule):
    def __init__(
        self, name: str, warmup: int = 0, inputs: list[str] | None = None, **params: Any
    ) -> None:
        super().__init__(name=name, warmup=warmup, **params)
        self.inputs = inputs or []

    @abstractmethod
    def compute(self, signals: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
        ...

    @final
    def run(self, signals: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
        result = self.compute(signals, **kwargs)
        if not isinstance(result, pd.DataFrame):
            raise TypeError(
                f"portfolio '{self.name}'.compute must return a DataFrame, "
                f"got {type(result).__name__}"
            )
        return result

    @staticmethod
    def normalize_weights(weights: pd.DataFrame, max_leverage: float = 1.0) -> pd.DataFrame:
        abs_sum = weights.abs().sum(axis=1).replace(0, 1.0)
        scale = (max_leverage / abs_sum).clip(upper=1.0)
        return weights.mul(scale, axis=0)

    @staticmethod
    def apply_position_limits(
        weights: pd.DataFrame, max_position_pct: float
    ) -> pd.DataFrame:
        return weights.clip(lower=-max_position_pct, upper=max_position_pct)
