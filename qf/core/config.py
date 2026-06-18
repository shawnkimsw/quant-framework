from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, field_validator, model_validator

from qf.core.types import Frequency


class FactorConfig(BaseModel):
    name: str
    module: str
    class_name: str
    params: dict[str, Any] = {}
    warmup: int = 0

    @field_validator("warmup")
    @classmethod
    def warmup_non_negative(cls, v: int) -> int:
        if v < 0:
            raise ValueError("warmup must be non-negative")
        return v


class SignalConfig(BaseModel):
    name: str
    module: str
    class_name: str
    params: dict[str, Any] = {}
    inputs: list[str] = []

    @field_validator("inputs")
    @classmethod
    def inputs_non_empty(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("signals must declare at least one input")
        return v


class PortfolioConfig(BaseModel):
    name: str
    module: str
    class_name: str
    params: dict[str, Any] = {}
    inputs: list[str] = []

    @field_validator("inputs")
    @classmethod
    def inputs_non_empty(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("portfolio must declare at least one input")
        return v


class DataConfig(BaseModel):
    source: Literal["csv", "yfinance", "ccxt"]
    params: dict[str, Any] = {}
    frequency: Frequency = Frequency.DAILY


class BacktestConfig(BaseModel):
    start: date | None = None
    end: date | None = None
    initial_capital: float = 1_000_000.0
    transaction_cost_bps: float = 5.0
    slippage_bps: float = 2.0

    @field_validator("initial_capital")
    @classmethod
    def capital_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("initial_capital must be positive")
        return v

    @field_validator("transaction_cost_bps", "slippage_bps")
    @classmethod
    def costs_non_negative(cls, v: float) -> float:
        if v < 0:
            raise ValueError("cost parameters must be non-negative")
        return v


class RiskConfig(BaseModel):
    max_position_pct: float = 1.0
    max_drawdown_pct: float = 0.25
    max_leverage: float = 1.0

    @field_validator("max_position_pct", "max_leverage")
    @classmethod
    def positive_constraint(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("risk constraint must be positive")
        return v

    @field_validator("max_drawdown_pct")
    @classmethod
    def drawdown_in_range(cls, v: float) -> float:
        if not 0 < v <= 1:
            raise ValueError("max_drawdown_pct must be in (0, 1]")
        return v


class StrategyConfig(BaseModel):
    name: str
    data: DataConfig
    factors: list[FactorConfig]
    signals: list[SignalConfig]
    portfolio: PortfolioConfig
    backtest: BacktestConfig = BacktestConfig()
    risk: RiskConfig | None = None

    @model_validator(mode="after")
    def validate_input_references(self) -> StrategyConfig:
        factor_names = {f.name for f in self.factors}
        signal_names = {s.name for s in self.signals}
        all_names = factor_names | signal_names

        for signal in self.signals:
            for inp in signal.inputs:
                if inp not in all_names:
                    raise ValueError(
                        f"signal '{signal.name}' references unknown input '{inp}'"
                    )

        for inp in self.portfolio.inputs:
            if inp not in all_names:
                raise ValueError(
                    f"portfolio references unknown input '{inp}'"
                )

        return self

    @model_validator(mode="after")
    def validate_no_cycles(self) -> StrategyConfig:
        signal_deps: dict[str, list[str]] = {}
        signal_names = {s.name for s in self.signals}
        for s in self.signals:
            signal_deps[s.name] = [i for i in s.inputs if i in signal_names]

        visited: set[str] = set()
        in_stack: set[str] = set()

        def dfs(node: str) -> None:
            if node in in_stack:
                raise ValueError(f"cycle detected in signal graph involving '{node}'")
            if node in visited:
                return
            in_stack.add(node)
            for dep in signal_deps.get(node, []):
                dfs(dep)
            in_stack.remove(node)
            visited.add(node)

        for name in signal_deps:
            dfs(name)

        return self
