import numpy as np
import pandas as pd
import pytest

from qf.backtest.metrics import (
    calmar_ratio,
    compute_metrics,
    conditional_var,
    max_drawdown,
    max_drawdown_duration,
    profit_factor,
    sharpe_ratio,
    sortino_ratio,
    total_return,
    value_at_risk,
    win_rate,
)


def _make_returns(values, freq="B"):
    dates = pd.date_range("2020-01-01", periods=len(values), freq=freq)
    return pd.Series(values, index=dates)


class TestTotalReturn:
    def test_positive(self):
        r = _make_returns([0.01, 0.02, 0.03])
        assert total_return(r) == pytest.approx((1.01 * 1.02 * 1.03) - 1)

    def test_zero(self):
        r = _make_returns([0.0, 0.0])
        assert total_return(r) == pytest.approx(0.0)


class TestSharpeRatio:
    def test_constant_positive(self):
        r = _make_returns([0.001] * 252)
        sr = sharpe_ratio(r)
        assert sr > 10

    def test_zero_vol(self):
        r = _make_returns([0.0, 0.0, 0.0])
        assert sharpe_ratio(r) == 0.0


class TestSortinoRatio:
    def test_no_downside(self):
        r = _make_returns([0.01, 0.02, 0.01])
        assert sortino_ratio(r) == float("inf")

    def test_mixed(self):
        r = _make_returns([0.01, -0.02, 0.01, -0.01])
        sr = sortino_ratio(r)
        assert isinstance(sr, float)


class TestMaxDrawdown:
    def test_monotonic_increase(self):
        r = _make_returns([0.01] * 10)
        assert max_drawdown(r) == pytest.approx(0.0)

    def test_known_drawdown(self):
        r = _make_returns([0.1, -0.5, 0.1])
        dd = max_drawdown(r)
        assert dd < 0
        assert abs(dd) > 0.4


class TestMaxDrawdownDuration:
    def test_no_drawdown(self):
        r = _make_returns([0.01] * 10)
        assert max_drawdown_duration(r) == 0

    def test_has_drawdown(self):
        r = _make_returns([0.1, -0.05, -0.05, -0.05, 0.2])
        dur = max_drawdown_duration(r)
        assert dur > 0


class TestWinRate:
    def test_all_wins(self):
        r = _make_returns([0.01, 0.02, 0.03])
        assert win_rate(r) == pytest.approx(1.0)

    def test_half(self):
        r = _make_returns([0.01, -0.01, 0.01, -0.01])
        assert win_rate(r) == pytest.approx(0.5)


class TestProfitFactor:
    def test_no_losses(self):
        r = _make_returns([0.01, 0.02])
        assert profit_factor(r) == float("inf")

    def test_known(self):
        r = _make_returns([0.03, -0.01])
        assert profit_factor(r) == pytest.approx(3.0)


class TestVaR:
    def test_basic(self):
        rng = np.random.RandomState(42)
        r = _make_returns(rng.randn(1000) * 0.01)
        var = value_at_risk(r, 0.95)
        assert var < 0


class TestCVaR:
    def test_worse_than_var(self):
        rng = np.random.RandomState(42)
        r = _make_returns(rng.randn(1000) * 0.01)
        var = value_at_risk(r, 0.95)
        cvar = conditional_var(r, 0.95)
        assert cvar <= var


class TestComputeMetrics:
    def test_returns_all_fields(self):
        rng = np.random.RandomState(42)
        r = _make_returns(rng.randn(252) * 0.01)
        m = compute_metrics(r)
        assert m.sharpe_ratio is not None
        assert m.max_drawdown <= 0
        assert 0 <= m.win_rate <= 1
