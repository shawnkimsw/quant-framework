import numpy as np
import pandas as pd

from qf.backtest.engine import VectorizedBacktester
from qf.core.config import BacktestConfig
from qf.core.pipeline import PipelineResult


def _make_data(n=100, n_assets=3, seed=42):
    rng = np.random.RandomState(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    cols = [f"a{i}" for i in range(n_assets)]

    returns = pd.DataFrame(rng.randn(n, n_assets) * 0.01, index=dates, columns=cols)
    weights = pd.DataFrame(
        np.ones((n, n_assets)) / n_assets, index=dates, columns=cols
    )

    return returns, weights


class TestVectorizedBacktester:
    def test_equity_curve_starts_at_capital(self):
        returns, weights = _make_data()
        pr = PipelineResult(weights=weights, warmup_periods=0)
        config = BacktestConfig(
            initial_capital=1_000_000, transaction_cost_bps=0, slippage_bps=0
        )
        bt = VectorizedBacktester(pr, returns, config)
        result = bt.run()
        assert result.equity_curve.iloc[0] == 1_000_000

    def test_zero_cost_no_drag(self):
        returns, weights = _make_data()
        pr = PipelineResult(weights=weights, warmup_periods=0)
        config = BacktestConfig(
            initial_capital=1_000_000, transaction_cost_bps=0, slippage_bps=0
        )
        bt = VectorizedBacktester(pr, returns, config)
        result = bt.run()
        assert result.transaction_costs.sum() == 0

    def test_costs_reduce_returns(self):
        returns, weights = _make_data()
        pr = PipelineResult(weights=weights, warmup_periods=0)
        config_no_cost = BacktestConfig(
            initial_capital=1_000_000, transaction_cost_bps=0, slippage_bps=0
        )
        config_with_cost = BacktestConfig(
            initial_capital=1_000_000, transaction_cost_bps=50, slippage_bps=20
        )
        r_no = VectorizedBacktester(pr, returns, config_no_cost).run()
        r_with = VectorizedBacktester(pr, returns, config_with_cost).run()
        assert r_with.equity_curve.iloc[-1] < r_no.equity_curve.iloc[-1]

    def test_all_cash_flat(self):
        returns, _ = _make_data()
        zero_weights = pd.DataFrame(
            0.0, index=returns.index, columns=returns.columns
        )
        pr = PipelineResult(weights=zero_weights, warmup_periods=0)
        config = BacktestConfig(initial_capital=1_000_000)
        bt = VectorizedBacktester(pr, returns, config)
        result = bt.run()
        assert result.equity_curve.iloc[-1] == 1_000_000

    def test_warmup_excluded(self):
        returns, weights = _make_data(n=100)
        pr = PipelineResult(weights=weights, warmup_periods=20)
        config = BacktestConfig(initial_capital=1_000_000)
        bt = VectorizedBacktester(pr, returns, config)
        result = bt.run()
        assert len(result.equity_curve) == 80

    def test_result_summary(self):
        returns, weights = _make_data()
        pr = PipelineResult(weights=weights, warmup_periods=0)
        config = BacktestConfig(initial_capital=1_000_000)
        bt = VectorizedBacktester(pr, returns, config)
        result = bt.run()
        summary = result.summary()
        assert "Sharpe" in summary
        assert "Max Drawdown" in summary
