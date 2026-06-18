import pytest
from pydantic import ValidationError

from qf.core.config import (
    BacktestConfig,
    DataConfig,
    FactorConfig,
    PortfolioConfig,
    RiskConfig,
    SignalConfig,
    StrategyConfig,
)


def _minimal_strategy(**overrides):
    base = dict(
        name="test",
        data=DataConfig(source="csv", params={"path": "/tmp"}),
        factors=[FactorConfig(name="f1", module="qf.factors.momentum", class_name="MomentumFactor")],
        signals=[SignalConfig(name="s1", module="qf.signals.threshold", class_name="ThresholdSignal", inputs=["f1"])],
        portfolio=PortfolioConfig(name="p1", module="qf.portfolio.equal_weight", class_name="EqualWeightPortfolio", inputs=["s1"]),
    )
    base.update(overrides)
    return StrategyConfig(**base)


class TestFactorConfig:
    def test_valid(self):
        fc = FactorConfig(name="mom", module="qf.factors.momentum", class_name="MomentumFactor")
        assert fc.warmup == 0

    def test_negative_warmup(self):
        with pytest.raises(ValidationError):
            FactorConfig(name="mom", module="m", class_name="C", warmup=-1)


class TestBacktestConfig:
    def test_defaults(self):
        bc = BacktestConfig()
        assert bc.initial_capital == 1_000_000
        assert bc.transaction_cost_bps == 5.0

    def test_negative_capital(self):
        with pytest.raises(ValidationError):
            BacktestConfig(initial_capital=-100)

    def test_negative_costs(self):
        with pytest.raises(ValidationError):
            BacktestConfig(transaction_cost_bps=-1)


class TestRiskConfig:
    def test_defaults(self):
        rc = RiskConfig()
        assert rc.max_leverage == 1.0

    def test_invalid_drawdown(self):
        with pytest.raises(ValidationError):
            RiskConfig(max_drawdown_pct=1.5)


class TestStrategyConfig:
    def test_valid_minimal(self):
        cfg = _minimal_strategy()
        assert cfg.name == "test"

    def test_unknown_signal_input(self):
        with pytest.raises(ValidationError, match="unknown input"):
            _minimal_strategy(
                signals=[
                    SignalConfig(
                        name="s1", module="m", class_name="C", inputs=["nonexistent"]
                    )
                ]
            )

    def test_unknown_portfolio_input(self):
        with pytest.raises(ValidationError, match="unknown input"):
            _minimal_strategy(
                portfolio=PortfolioConfig(
                    name="p1", module="m", class_name="C", inputs=["nonexistent"]
                )
            )

    def test_cycle_detection(self):
        with pytest.raises(ValidationError, match="cycle"):
            _minimal_strategy(
                factors=[FactorConfig(name="f1", module="m", class_name="C")],
                signals=[
                    SignalConfig(name="a", module="m", class_name="C", inputs=["b"]),
                    SignalConfig(name="b", module="m", class_name="C", inputs=["a"]),
                ],
                portfolio=PortfolioConfig(name="p1", module="m", class_name="C", inputs=["a"]),
            )

    def test_signal_inputs_required(self):
        with pytest.raises(ValidationError, match="at least one input"):
            SignalConfig(name="s1", module="m", class_name="C", inputs=[])
