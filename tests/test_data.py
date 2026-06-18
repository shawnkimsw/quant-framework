import numpy as np
import pandas as pd

from qf.data.utils import compute_returns, drop_illiquid, forward_fill_panel


class TestComputeReturns:
    def test_simple(self):
        prices = pd.DataFrame({"a": [100.0, 110.0, 121.0]})
        r = compute_returns(prices, method="simple")
        assert abs(r["a"].iloc[1] - 0.1) < 1e-10
        assert abs(r["a"].iloc[2] - 0.1) < 1e-10

    def test_log(self):
        prices = pd.DataFrame({"a": [100.0, 110.0]})
        r = compute_returns(prices, method="log")
        expected = np.log(110 / 100)
        assert abs(r["a"].iloc[1] - expected) < 1e-10

    def test_first_row_nan(self):
        prices = pd.DataFrame({"a": [100.0, 110.0]})
        r = compute_returns(prices)
        assert pd.isna(r["a"].iloc[0])


class TestForwardFill:
    def test_fills_nans(self):
        df = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
        filled = forward_fill_panel(df)
        assert filled["a"].iloc[1] == 1.0

    def test_limit(self):
        df = pd.DataFrame({"a": [1.0, np.nan, np.nan, 4.0]})
        filled = forward_fill_panel(df, limit=1)
        assert filled["a"].iloc[1] == 1.0
        assert pd.isna(filled["a"].iloc[2])


class TestDropIlliquid:
    def test_keeps_liquid(self):
        df = pd.DataFrame({
            "a": [1.0, 2.0, 3.0, 4.0, 5.0],
            "b": [1.0, np.nan, np.nan, np.nan, np.nan],
        })
        result = drop_illiquid(df, min_pct=0.5)
        assert "a" in result.columns
        assert "b" not in result.columns
