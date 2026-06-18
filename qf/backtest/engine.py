from __future__ import annotations

import pandas as pd

from qf.backtest.metrics import compute_metrics
from qf.backtest.result import BacktestResult
from qf.core.config import BacktestConfig, RiskConfig
from qf.core.pipeline import PipelineResult
from qf.risk.limits import RiskManager


class VectorizedBacktester:
    def __init__(
        self,
        pipeline_result: PipelineResult,
        returns: pd.DataFrame,
        config: BacktestConfig,
        risk_config: RiskConfig | None = None,
    ) -> None:
        self.weights = pipeline_result.weights
        self.returns = returns
        self.config = config
        self.warmup = pipeline_result.warmup_periods
        self.risk_manager = RiskManager(risk_config) if risk_config else None

    def run(self) -> BacktestResult:
        weights = self.weights.copy()
        returns = self.returns.copy()

        common_idx = weights.index.intersection(returns.index)
        weights = weights.loc[common_idx]
        returns = returns.loc[common_idx]

        common_cols = weights.columns.intersection(returns.columns)
        weights = weights[common_cols]
        returns = returns[common_cols]

        if self.warmup > 0 and len(weights) > self.warmup:
            weights = weights.iloc[self.warmup:]
            returns = returns.loc[weights.index]

        if self.risk_manager:
            weights = self.risk_manager.apply_position_limits(weights)
            weights = self.risk_manager.apply_leverage_limit(weights)

        lagged_weights = weights.shift(1).fillna(0)

        portfolio_returns = (lagged_weights * returns).sum(axis=1)

        turnover = lagged_weights.diff().abs().sum(axis=1)
        turnover.iloc[0] = lagged_weights.iloc[0].abs().sum()

        cost_bps = (self.config.transaction_cost_bps + self.config.slippage_bps) / 10_000
        transaction_costs = turnover * cost_bps

        net_returns = portfolio_returns - transaction_costs

        equity = self.config.initial_capital * (1 + net_returns).cumprod()

        metrics = compute_metrics(
            net_returns,
            turnover=turnover,
            transaction_costs=transaction_costs,
        )

        return BacktestResult(
            equity_curve=equity,
            returns=net_returns,
            weights_history=lagged_weights,
            turnover=turnover,
            transaction_costs=transaction_costs,
            metrics=metrics,
        )
