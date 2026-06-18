from __future__ import annotations

from typing import Any

import pandas as pd

from qf.core.factor import BaseFactor


class MomentumFactor(BaseFactor):
    def __init__(self, name: str = "momentum", lookback: int = 21, warmup: int = 0, **kwargs: Any) -> None:
        super().__init__(name=name, warmup=max(warmup, lookback), **kwargs)
        self.lookback = lookback

    def compute(self, prices: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
        return prices.pct_change(self.lookback)
