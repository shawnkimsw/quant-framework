from __future__ import annotations

from abc import abstractmethod
from typing import Any, final

import numpy as np
import pandas as pd

from qf.core.base import BaseModule


class BaseFactor(BaseModule):
    def __init__(self, name: str, warmup: int = 0, eod: bool = True, **params: Any) -> None:
        super().__init__(name=name, warmup=warmup, **params)
        self.eod = eod

    @abstractmethod
    def compute(self, prices: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
        ...

    @final
    def run(self, prices: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
        if len(prices) < self.total_warmup:
            raise ValueError(
                f"factor '{self.name}' requires {self.total_warmup} warmup bars, "
                f"got {len(prices)}"
            )
        result = self.compute(prices, **kwargs)
        if not isinstance(result, pd.DataFrame):
            raise TypeError(
                f"factor '{self.name}'.compute must return a DataFrame, "
                f"got {type(result).__name__}"
            )
        if self.eod:
            result = result.shift(1)
        return result

    @staticmethod
    def rolling_zscore(df: pd.DataFrame, window: int) -> pd.DataFrame:
        mean = df.rolling(window).mean()
        std = df.rolling(window).std(ddof=1)
        return (df - mean) / std.replace(0, np.nan)

    @staticmethod
    def cross_sectional_rank(df: pd.DataFrame) -> pd.DataFrame:
        return df.rank(axis=1, pct=True)

    @staticmethod
    def ts_normalize(df: pd.DataFrame, window: int) -> pd.DataFrame:
        return BaseFactor.rolling_zscore(df, window)
