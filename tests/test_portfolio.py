import numpy as np
import pandas as pd

from qf.portfolio.equal_weight import EqualWeightPortfolio
from qf.portfolio.signal_weight import SignalWeightPortfolio


def _make_signal(n=30, n_assets=5, seed=42):
    rng = np.random.RandomState(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    data = rng.choice([-1.0, 0.0, 1.0], size=(n, n_assets))
    return pd.DataFrame(data, index=dates, columns=[f"a{i}" for i in range(n_assets)])


class TestEqualWeightPortfolio:
    def test_weights_sum(self):
        signal = _make_signal()
        port = EqualWeightPortfolio(inputs=["s1"])
        weights = port.run(signal)
        for _, row in weights.iterrows():
            active = (row != 0).sum()
            if active > 0:
                assert abs(row.abs().sum() - 1.0) < 1e-10

    def test_zero_signal(self):
        dates = pd.date_range("2020-01-01", periods=5, freq="B")
        signal = pd.DataFrame(0.0, index=dates, columns=["a", "b"])
        port = EqualWeightPortfolio(inputs=["s1"])
        weights = port.run(signal)
        assert (weights == 0).all().all()


class TestSignalWeightPortfolio:
    def test_leverage_target(self):
        signal = _make_signal()
        port = SignalWeightPortfolio(target_leverage=1.0, inputs=["s1"])
        weights = port.run(signal)
        for _, row in weights.iterrows():
            if row.abs().sum() > 0:
                assert abs(row.abs().sum() - 1.0) < 1e-10

    def test_double_leverage(self):
        signal = _make_signal()
        port = SignalWeightPortfolio(target_leverage=2.0, inputs=["s1"])
        weights = port.run(signal)
        for _, row in weights.iterrows():
            if row.abs().sum() > 0:
                assert abs(row.abs().sum() - 2.0) < 1e-10
