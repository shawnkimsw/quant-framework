import numpy as np
import pandas as pd

from qf.factors.mean_reversion import MeanReversionFactor
from qf.factors.momentum import MomentumFactor
from qf.factors.volatility import VolatilityFactor


def _make_prices(n=100, n_assets=4, seed=42):
    rng = np.random.RandomState(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    returns = rng.randn(n, n_assets) * 0.01
    prices = pd.DataFrame(
        100 * np.exp(np.cumsum(returns, axis=0)),
        index=dates,
        columns=[f"asset_{i}" for i in range(n_assets)],
    )
    return prices


class TestMomentumFactor:
    def test_output_shape(self):
        prices = _make_prices()
        f = MomentumFactor(lookback=21, eod=False)
        result = f.run(prices)
        assert result.shape == prices.shape

    def test_warmup_nans(self):
        prices = _make_prices()
        f = MomentumFactor(lookback=21, eod=False)
        result = f.run(prices)
        assert result.iloc[:21].isna().all().all()

    def test_eod_shift(self):
        prices = _make_prices()
        f_eod = MomentumFactor(lookback=5, eod=True)
        f_no_eod = MomentumFactor(lookback=5, eod=False)
        eod_result = f_eod.run(prices)
        raw_result = f_no_eod.run(prices)
        pd.testing.assert_frame_equal(eod_result.iloc[1:], raw_result.shift(1).iloc[1:])

    def test_ascending_prices_positive(self):
        dates = pd.date_range("2020-01-01", periods=50, freq="B")
        prices = pd.DataFrame(
            {"a": np.linspace(100, 200, 50)}, index=dates
        )
        f = MomentumFactor(lookback=10, eod=False)
        result = f.run(prices)
        assert (result.iloc[10:] > 0).all().all()


class TestMeanReversionFactor:
    def test_output_shape(self):
        prices = _make_prices()
        f = MeanReversionFactor(window=20, eod=False)
        result = f.run(prices)
        assert result.shape == prices.shape

    def test_sign(self):
        dates = pd.date_range("2020-01-01", periods=50, freq="B")
        values = np.ones(50) * 100.0
        values[-1] = 120.0
        prices = pd.DataFrame({"a": values}, index=dates)
        f = MeanReversionFactor(window=20, eod=False)
        result = f.run(prices)
        assert result.iloc[-1]["a"] < 0


class TestVolatilityFactor:
    def test_output_shape(self):
        prices = _make_prices()
        f = VolatilityFactor(window=20, eod=False)
        result = f.run(prices)
        assert result.shape == prices.shape

    def test_positive_values(self):
        prices = _make_prices()
        f = VolatilityFactor(window=20, eod=False)
        result = f.run(prices)
        valid = result.dropna()
        assert (valid >= 0).all().all()
