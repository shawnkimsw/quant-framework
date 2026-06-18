from __future__ import annotations

from typing import Any

import pandas as pd

from qf.core.portfolio import BasePortfolio


class SignalWeightPortfolio(BasePortfolio):
    def __init__(
        self, name: str = "signal_weight", target_leverage: float = 1.0, **kwargs: Any
    ) -> None:
        super().__init__(name=name, **kwargs)
        self.target_leverage = target_leverage

    def compute(self, signals: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
        abs_sum = signals.abs().sum(axis=1).replace(0, 1.0)
        weights = signals.div(abs_sum, axis=0) * self.target_leverage
        return weights
