import numpy as np
import pandas as pd

from qf.core.config import RiskConfig
from qf.risk.limits import RiskManager


def _make_weights(n=20, n_assets=4):
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    cols = [f"a{i}" for i in range(n_assets)]
    data = np.random.RandomState(42).randn(n, n_assets) * 0.5
    return pd.DataFrame(data, index=dates, columns=cols)


class TestRiskManager:
    def test_position_limits(self):
        weights = _make_weights()
        rm = RiskManager(RiskConfig(max_position_pct=0.25))
        clipped = rm.apply_position_limits(weights)
        assert clipped.max().max() <= 0.25 + 1e-10
        assert clipped.min().min() >= -0.25 - 1e-10

    def test_leverage_limit(self):
        weights = _make_weights()
        rm = RiskManager(RiskConfig(max_leverage=1.0))
        limited = rm.apply_leverage_limit(weights)
        abs_sums = limited.abs().sum(axis=1)
        assert (abs_sums <= 1.0 + 1e-10).all()

    def test_drawdown_control(self):
        weights = _make_weights()
        dates = weights.index
        equity = pd.Series(
            [100] * 10 + [75] * 10, index=dates
        )
        rm = RiskManager(RiskConfig(max_drawdown_pct=0.20))
        controlled = rm.apply_drawdown_control(weights, equity)
        assert (controlled.iloc[10:] == 0).all().all()
