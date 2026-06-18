from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from qf.core.factor import BaseFactor


class MeanReversionFactor(BaseFactor):
    def __init__(self, name: str = "mean_reversion", window: int = 20, warmup: int = 0, **kwargs: Any) -> None:
        super().__init__(name=name, warmup=max(warmup, window), **kwargs)
        self.window = window

    def compute(self, prices: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
        rolling_mean = prices.rolling(self.window).mean()
        rolling_std = prices.rolling(self.window).std(ddof=1)
        return -(prices - rolling_mean) / rolling_std.replace(0, np.nan)
