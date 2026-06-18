import numpy as np
import pandas as pd

from qf.core.config import (
    DataConfig,
    FactorConfig,
    PortfolioConfig,
    SignalConfig,
    StrategyConfig,
)
from qf.core.pipeline import Pipeline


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


def _make_config():
    return StrategyConfig(
        name="test_pipeline",
        data=DataConfig(source="csv", params={"path": "/tmp"}),
        factors=[
            FactorConfig(
                name="mom",
                module="qf.factors.momentum",
                class_name="MomentumFactor",
                params={"lookback": 10},
                warmup=10,
            )
        ],
        signals=[
            SignalConfig(
                name="mom_signal",
                module="qf.signals.threshold",
                class_name="ThresholdSignal",
                params={"upper": 0.0, "lower": 0.0},
                inputs=["mom"],
            )
        ],
        portfolio=PortfolioConfig(
            name="ew",
            module="qf.portfolio.equal_weight",
            class_name="EqualWeightPortfolio",
            inputs=["mom_signal"],
        ),
    )


class TestPipeline:
    def test_end_to_end(self):
        config = _make_config()
        pipeline = Pipeline(config)
        prices = _make_prices()
        result = pipeline.run(prices)

        assert "mom" in result.factors
        assert "mom_signal" in result.signals
        assert result.weights.shape[0] == prices.shape[0]
        assert result.weights.shape[1] == prices.shape[1]

    def test_factor_output_shape(self):
        config = _make_config()
        pipeline = Pipeline(config)
        prices = _make_prices()
        result = pipeline.run(prices)
        assert result.factors["mom"].shape == prices.shape

    def test_signal_values(self):
        config = _make_config()
        pipeline = Pipeline(config)
        prices = _make_prices()
        result = pipeline.run(prices)
        unique = set(result.signals["mom_signal"].values.flatten()) - {np.nan}
        assert unique <= {-1.0, 0.0, 1.0}

    def test_composable_signals(self):
        config = StrategyConfig(
            name="composite_test",
            data=DataConfig(source="csv", params={"path": "/tmp"}),
            factors=[
                FactorConfig(
                    name="mom",
                    module="qf.factors.momentum",
                    class_name="MomentumFactor",
                    params={"lookback": 10},
                    warmup=10,
                ),
                FactorConfig(
                    name="mr",
                    module="qf.factors.mean_reversion",
                    class_name="MeanReversionFactor",
                    params={"window": 10},
                    warmup=10,
                ),
            ],
            signals=[
                SignalConfig(
                    name="s_mom",
                    module="qf.signals.threshold",
                    class_name="ThresholdSignal",
                    params={"upper": 0.0, "lower": 0.0},
                    inputs=["mom"],
                ),
                SignalConfig(
                    name="s_mr",
                    module="qf.signals.threshold",
                    class_name="ThresholdSignal",
                    params={"upper": 0.5, "lower": -0.5},
                    inputs=["mr"],
                ),
                SignalConfig(
                    name="combined",
                    module="qf.signals.composite",
                    class_name="CompositeSignal",
                    params={"method": "equal_weight"},
                    inputs=["s_mom", "s_mr"],
                ),
            ],
            portfolio=PortfolioConfig(
                name="ew",
                module="qf.portfolio.equal_weight",
                class_name="EqualWeightPortfolio",
                inputs=["combined"],
            ),
        )

        pipeline = Pipeline(config)
        prices = _make_prices()
        result = pipeline.run(prices)

        assert "combined" in result.signals
        assert result.weights.shape == prices.shape
