from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PerformanceMetrics:
    total_return: float
    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    max_drawdown_duration: int
    calmar_ratio: float
    win_rate: float
    profit_factor: float
    skewness: float
    kurtosis: float
    var_95: float
    cvar_95: float
    avg_turnover: float | None = None
    total_transaction_costs: float | None = None
    net_sharpe: float | None = None


def _annualization_factor(returns: pd.Series) -> float:
    if not isinstance(returns.index, pd.DatetimeIndex):
        return 252.0
    diffs = returns.index.to_series().diff().dropna()
    if diffs.empty:
        return 252.0
    median_seconds = diffs.dt.total_seconds().median()
    if median_seconds < 300:
        return 252 * 6.5 * 60
    if median_seconds < 7200:
        return 252 * 6.5
    if median_seconds < 172800:
        return 252.0
    return 52.0


def total_return(returns: pd.Series) -> float:
    return float((1 + returns).prod() - 1)


def annualized_return(returns: pd.Series, ann_factor: float | None = None) -> float:
    af = ann_factor or _annualization_factor(returns)
    tr = total_return(returns)
    n = len(returns)
    if n == 0 or tr <= -1:
        return -1.0
    return float((1 + tr) ** (af / n) - 1)


def annualized_volatility(returns: pd.Series, ann_factor: float | None = None) -> float:
    af = ann_factor or _annualization_factor(returns)
    return float(returns.std(ddof=1) * np.sqrt(af))


def sharpe_ratio(
    returns: pd.Series, risk_free_rate: float = 0.0, ann_factor: float | None = None
) -> float:
    af = ann_factor or _annualization_factor(returns)
    excess = returns - risk_free_rate / af
    vol = excess.std(ddof=1)
    if vol == 0:
        return 0.0
    return float(excess.mean() / vol * np.sqrt(af))


def sortino_ratio(
    returns: pd.Series, risk_free_rate: float = 0.0, ann_factor: float | None = None
) -> float:
    af = ann_factor or _annualization_factor(returns)
    excess = returns - risk_free_rate / af
    downside = excess[excess < 0]
    if downside.empty:
        return float("inf")
    down_vol = float(np.sqrt((downside**2).mean()))
    if down_vol == 0:
        return float("inf")
    return float(excess.mean() / down_vol * np.sqrt(af))


def max_drawdown(returns: pd.Series) -> float:
    equity = (1 + returns).cumprod()
    peak = equity.cummax()
    dd = (equity - peak) / peak
    return float(dd.min())


def max_drawdown_duration(returns: pd.Series) -> int:
    equity = (1 + returns).cumprod()
    peak = equity.cummax()
    underwater = equity < peak
    if not underwater.any():
        return 0
    groups = (~underwater).cumsum()
    durations = underwater.groupby(groups).sum()
    return int(durations.max())


def calmar_ratio(returns: pd.Series, ann_factor: float | None = None) -> float:
    mdd = abs(max_drawdown(returns))
    if mdd == 0:
        return float("inf")
    ar = annualized_return(returns, ann_factor)
    return float(ar / mdd)


def win_rate(returns: pd.Series) -> float:
    if len(returns) == 0:
        return 0.0
    return float((returns > 0).sum() / len(returns))


def profit_factor(returns: pd.Series) -> float:
    gains = returns[returns > 0].sum()
    losses = abs(returns[returns < 0].sum())
    if losses == 0:
        return float("inf")
    return float(gains / losses)


def value_at_risk(returns: pd.Series, confidence: float = 0.95) -> float:
    return float(returns.quantile(1 - confidence))


def conditional_var(returns: pd.Series, confidence: float = 0.95) -> float:
    var = value_at_risk(returns, confidence)
    tail = returns[returns <= var]
    if tail.empty:
        return var
    return float(tail.mean())


def compute_metrics(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    turnover: pd.Series | None = None,
    transaction_costs: pd.Series | None = None,
) -> PerformanceMetrics:
    af = _annualization_factor(returns)

    avg_to = float(turnover.mean()) if turnover is not None else None
    total_tc = float(transaction_costs.sum()) if transaction_costs is not None else None

    net_sr = None
    if transaction_costs is not None:
        net_returns = returns - transaction_costs
        net_sr = sharpe_ratio(net_returns, risk_free_rate, af)

    return PerformanceMetrics(
        total_return=total_return(returns),
        annualized_return=annualized_return(returns, af),
        annualized_volatility=annualized_volatility(returns, af),
        sharpe_ratio=sharpe_ratio(returns, risk_free_rate, af),
        sortino_ratio=sortino_ratio(returns, risk_free_rate, af),
        max_drawdown=max_drawdown(returns),
        max_drawdown_duration=max_drawdown_duration(returns),
        calmar_ratio=calmar_ratio(returns, af),
        win_rate=win_rate(returns),
        profit_factor=profit_factor(returns),
        skewness=float(returns.skew()),
        kurtosis=float(returns.kurtosis()),
        var_95=value_at_risk(returns),
        cvar_95=conditional_var(returns),
        avg_turnover=avg_to,
        total_transaction_costs=total_tc,
        net_sharpe=net_sr,
    )
