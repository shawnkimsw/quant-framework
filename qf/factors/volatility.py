from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from qf.core.factor import BaseFactor


class VolatilityFactor(BaseFactor):
    def __init__(
        self, name: str = "volatility", window: int = 20, annualize: bool = True, warmup: int = 0, **kwargs: Any
    ) -> None:
        super().__init__(name=name, warmup=max(warmup, window + 1), **kwargs)
        self.window = window
        self.annualize = annualize

    def compute(self, prices: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
        returns = prices.pct_change()
        vol = returns.rolling(self.window).std(ddof=1)
        if self.annualize:
            vol = vol * np.sqrt(252)
        return vol
