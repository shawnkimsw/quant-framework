from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from qf.backtest.metrics import PerformanceMetrics


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    returns: pd.Series
    weights_history: pd.DataFrame
    turnover: pd.Series
    transaction_costs: pd.Series
    metrics: PerformanceMetrics

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame({
            "equity": self.equity_curve,
            "returns": self.returns,
            "turnover": self.turnover,
            "transaction_costs": self.transaction_costs,
        })

    def summary(self) -> str:
        m = self.metrics
        lines = [
            f"{'Total Return':.<30} {m.total_return:>10.2%}",
            f"{'Annualized Return':.<30} {m.annualized_return:>10.2%}",
            f"{'Annualized Volatility':.<30} {m.annualized_volatility:>10.2%}",
            f"{'Sharpe Ratio':.<30} {m.sharpe_ratio:>10.3f}",
            f"{'Sortino Ratio':.<30} {m.sortino_ratio:>10.3f}",
            f"{'Max Drawdown':.<30} {m.max_drawdown:>10.2%}",
            f"{'Max Drawdown Duration':.<30} {m.max_drawdown_duration:>10d} bars",
            f"{'Calmar Ratio':.<30} {m.calmar_ratio:>10.3f}",
            f"{'Win Rate':.<30} {m.win_rate:>10.2%}",
            f"{'Profit Factor':.<30} {m.profit_factor:>10.3f}",
            f"{'Skewness':.<30} {m.skewness:>10.3f}",
            f"{'Kurtosis':.<30} {m.kurtosis:>10.3f}",
            f"{'VaR (95%)':.<30} {m.var_95:>10.4f}",
            f"{'CVaR (95%)':.<30} {m.cvar_95:>10.4f}",
        ]
        if m.avg_turnover is not None:
            lines.append(f"{'Avg Turnover':.<30} {m.avg_turnover:>10.4f}")
        if m.net_sharpe is not None:
            lines.append(f"{'Net Sharpe':.<30} {m.net_sharpe:>10.3f}")
        return "\n".join(lines)
