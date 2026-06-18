from __future__ import annotations

import pandas as pd

from qf.core.config import RiskConfig


class RiskManager:
    def __init__(self, config: RiskConfig) -> None:
        self.config = config

    def apply_position_limits(self, weights: pd.DataFrame) -> pd.DataFrame:
        cap = self.config.max_position_pct
        return weights.clip(lower=-cap, upper=cap)

    def apply_leverage_limit(self, weights: pd.DataFrame) -> pd.DataFrame:
        max_lev = self.config.max_leverage
        abs_sum = weights.abs().sum(axis=1).replace(0, 1.0)
        scale = (max_lev / abs_sum).clip(upper=1.0)
        return weights.mul(scale, axis=0)

    def apply_drawdown_control(
        self, weights: pd.DataFrame, equity_curve: pd.Series
    ) -> pd.DataFrame:
        peak = equity_curve.cummax()
        drawdown = (equity_curve - peak) / peak
        max_dd = self.config.max_drawdown_pct

        scale = pd.Series(1.0, index=weights.index)
        breached = drawdown.abs() > max_dd * 0.8
        scale[breached] = 0.5
        fully_breached = drawdown.abs() > max_dd
        scale[fully_breached] = 0.0

        return weights.mul(scale, axis=0)
