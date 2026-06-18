import numpy as np
import pandas as pd

from qf.signals.composite import CompositeSignal
from qf.signals.rank import CrossSectionalRankSignal
from qf.signals.threshold import ThresholdSignal


def _make_factor(n=50, n_assets=5, seed=42):
    rng = np.random.RandomState(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    data = rng.randn(n, n_assets)
    return pd.DataFrame(data, index=dates, columns=[f"a{i}" for i in range(n_assets)])


class TestThresholdSignal:
    def test_output_values(self):
        factor = _make_factor()
        sig = ThresholdSignal(upper=0.5, lower=-0.5, inputs=["f1"])
        result = sig.run({"f1": factor})
        unique_vals = set(result.values.flatten())
        assert unique_vals <= {-1.0, 0.0, 1.0}

    def test_upper_lower(self):
        dates = pd.date_range("2020-01-01", periods=3, freq="B")
        factor = pd.DataFrame({"a": [1.0, 0.0, -1.0]}, index=dates)
        sig = ThresholdSignal(upper=0.5, lower=-0.5, inputs=["f1"])
        result = sig.run({"f1": factor})
        assert result["a"].tolist() == [1.0, 0.0, -1.0]


class TestCrossSectionalRankSignal:
    def test_output_values(self):
        factor = _make_factor()
        sig = CrossSectionalRankSignal(long_pct=0.2, short_pct=0.2, inputs=["f1"])
        result = sig.run({"f1": factor})
        unique_vals = set(result.values.flatten())
        assert unique_vals <= {-1.0, 0.0, 1.0}

    def test_long_short_count(self):
        factor = _make_factor(n_assets=10)
        sig = CrossSectionalRankSignal(long_pct=0.2, short_pct=0.2, inputs=["f1"])
        result = sig.run({"f1": factor})
        for _, row in result.iterrows():
            n_long = (row == 1.0).sum()
            n_short = (row == -1.0).sum()
            assert n_long >= 1
            assert n_short >= 1


class TestCompositeSignal:
    def test_equal_weight(self):
        f1 = _make_factor(seed=1)
        f2 = _make_factor(seed=2)
        sig = CompositeSignal(method="equal_weight", inputs=["s1", "s2"])
        result = sig.run({"s1": f1, "s2": f2})
        expected = (f1 + f2) / 2
        np.testing.assert_allclose(result.values, expected.values, atol=1e-10)

    def test_weighted(self):
        f1 = _make_factor(seed=1)
        f2 = _make_factor(seed=2)
        sig = CompositeSignal(method="weighted", weights=[0.7, 0.3], inputs=["s1", "s2"])
        result = sig.run({"s1": f1, "s2": f2})
        expected = f1 * 0.7 + f2 * 0.3
        pd.testing.assert_frame_equal(result, expected)
