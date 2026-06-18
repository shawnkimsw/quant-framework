from __future__ import annotations

from abc import abstractmethod
from typing import Any, final

import pandas as pd

from qf.core.base import BaseModule


class BaseSignal(BaseModule):
    def __init__(
        self, name: str, warmup: int = 0, inputs: list[str] | None = None, **params: Any
    ) -> None:
        super().__init__(name=name, warmup=warmup, **params)
        self.inputs = inputs or []
        self._input_modules: list[BaseModule] = []

    def bind_inputs(self, modules: list[BaseModule]) -> None:
        self._input_modules = modules

    @property
    def total_warmup(self) -> int:
        if self._input_modules:
            return self.warmup + max(m.total_warmup for m in self._input_modules)
        return self.warmup

    @abstractmethod
    def compute(self, factors: dict[str, pd.DataFrame], **kwargs: Any) -> pd.DataFrame:
        ...

    @final
    def run(self, factors: dict[str, pd.DataFrame], **kwargs: Any) -> pd.DataFrame:
        result = self.compute(factors, **kwargs)
        if not isinstance(result, pd.DataFrame):
            raise TypeError(
                f"signal '{self.name}'.compute must return a DataFrame, "
                f"got {type(result).__name__}"
            )
        return result

    @staticmethod
    def combine_equal_weight(signals: list[pd.DataFrame]) -> pd.DataFrame:
        stacked = pd.concat(signals, axis=0)
        return stacked.groupby(level=0).mean()

    @staticmethod
    def combine_weighted(
        signals: list[pd.DataFrame], weights: list[float]
    ) -> pd.DataFrame:
        total = sum(weights)
        result = sum(s * (w / total) for s, w in zip(signals, weights))
        return result

    @staticmethod
    def combine_rank_average(signals: list[pd.DataFrame]) -> pd.DataFrame:
        ranked = [s.rank(axis=1, pct=True) for s in signals]
        return BaseSignal.combine_equal_weight(ranked)
