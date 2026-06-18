from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from qf.core.config import StrategyConfig
from qf.core.factor import BaseFactor
from qf.core.portfolio import BasePortfolio
from qf.core.registry import registry
from qf.core.signal import BaseSignal


@dataclass
class PipelineResult:
    factors: dict[str, pd.DataFrame] = field(default_factory=dict)
    signals: dict[str, pd.DataFrame] = field(default_factory=dict)
    weights: pd.DataFrame = field(default_factory=pd.DataFrame)
    warmup_periods: int = 0


class Pipeline:
    def __init__(self, config: StrategyConfig) -> None:
        self.config = config
        self._factors: dict[str, BaseFactor] = {}
        self._signals: dict[str, BaseSignal] = {}
        self._portfolio: BasePortfolio | None = None
        self._build()

    def _build(self) -> None:
        for fc in self.config.factors:
            cls = registry.resolve(fc.module, fc.class_name, expected_base=BaseFactor)
            params = dict(fc.params)
            params.pop("warmup", None)
            self._factors[fc.name] = cls(name=fc.name, warmup=fc.warmup, **params)

        signal_order = self._topological_sort_signals()
        for name in signal_order:
            sc = next(s for s in self.config.signals if s.name == name)
            cls = registry.resolve(sc.module, sc.class_name, expected_base=BaseSignal)
            sig = cls(name=sc.name, inputs=sc.inputs, **sc.params)
            input_modules = []
            for inp in sc.inputs:
                if inp in self._factors:
                    input_modules.append(self._factors[inp])
                elif inp in self._signals:
                    input_modules.append(self._signals[inp])
            sig.bind_inputs(input_modules)
            self._signals[sc.name] = sig

        pc = self.config.portfolio
        cls = registry.resolve(pc.module, pc.class_name, expected_base=BasePortfolio)
        self._portfolio = cls(name=pc.name, inputs=pc.inputs, **pc.params)

    def _topological_sort_signals(self) -> list[str]:
        signal_names = {s.name for s in self.config.signals}
        deps: dict[str, list[str]] = {}
        for s in self.config.signals:
            deps[s.name] = [i for i in s.inputs if i in signal_names]

        sorted_names: list[str] = []
        visited: set[str] = set()

        def visit(name: str) -> None:
            if name in visited:
                return
            visited.add(name)
            for dep in deps.get(name, []):
                visit(dep)
            sorted_names.append(name)

        for name in deps:
            visit(name)
        return sorted_names

    @property
    def total_warmup(self) -> int:
        factor_warmup = max((f.total_warmup for f in self._factors.values()), default=0)
        signal_warmup = max((s.total_warmup for s in self._signals.values()), default=0)
        portfolio_warmup = self._portfolio.total_warmup if self._portfolio else 0
        return factor_warmup + signal_warmup + portfolio_warmup

    def run(self, prices: pd.DataFrame) -> PipelineResult:
        factor_results: dict[str, pd.DataFrame] = {}
        for name, factor in self._factors.items():
            factor_results[name] = factor.run(prices)

        available: dict[str, pd.DataFrame] = dict(factor_results)
        signal_results: dict[str, pd.DataFrame] = {}
        signal_order = self._topological_sort_signals()
        for name in signal_order:
            sig = self._signals[name]
            inputs = {inp: available[inp] for inp in sig.inputs}
            result = sig.run(inputs)
            signal_results[name] = result
            available[name] = result

        portfolio_inputs = [available[inp] for inp in self._portfolio.inputs]
        if len(portfolio_inputs) == 1:
            combined_signal = portfolio_inputs[0]
        else:
            combined_signal = BaseSignal.combine_equal_weight(portfolio_inputs)

        weights = self._portfolio.run(combined_signal)

        return PipelineResult(
            factors=factor_results,
            signals=signal_results,
            weights=weights,
            warmup_periods=self.total_warmup,
        )
