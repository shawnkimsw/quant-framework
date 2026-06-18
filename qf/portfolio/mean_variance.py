from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from qf.core.portfolio import BasePortfolio


class MeanVariancePortfolio(BasePortfolio):
    def __init__(
        self,
        name: str = "mean_variance",
        cov_window: int = 60,
        risk_aversion: float = 1.0,
        shrinkage: float = 0.1,
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, warmup=cov_window, **kwargs)
        self.cov_window = cov_window
        self.risk_aversion = risk_aversion
        self.shrinkage = shrinkage

    def compute(self, signals: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
        prices = kwargs.get("prices")
        if prices is None:
            return self._fallback_weights(signals)

        returns = prices.pct_change().dropna()
        weights_list = []
        index_list = []

        for i in range(self.cov_window, len(returns)):
            window = returns.iloc[i - self.cov_window : i]
            t = returns.index[i]

            if t not in signals.index:
                continue

            sig = signals.loc[t]
            active = sig[sig != 0].index
            if active.empty:
                weights_list.append(pd.Series(0.0, index=signals.columns))
                index_list.append(t)
                continue

            w = self._optimize_slice(window[active], sig[active])
            full_w = pd.Series(0.0, index=signals.columns)
            full_w[active] = w
            weights_list.append(full_w)
            index_list.append(t)

        if not weights_list:
            return pd.DataFrame(0.0, index=signals.index, columns=signals.columns)

        return pd.DataFrame(weights_list, index=index_list).reindex(
            signals.index, method="ffill"
        ).fillna(0)

    def _optimize_slice(self, returns: pd.DataFrame, signal: pd.Series) -> pd.Series:
        n = len(returns.columns)
        cov = returns.cov().values

        # Ledoit-Wolf shrinkage toward diagonal
        diag = np.diag(np.diag(cov))
        cov = (1 - self.shrinkage) * cov + self.shrinkage * diag

        # Ridge regularization for numerical stability
        cov += 1e-6 * np.eye(n)

        mu = signal.values.astype(float)
        try:
            inv_cov = np.linalg.solve(cov, np.eye(n))
            w = inv_cov @ mu / self.risk_aversion
        except np.linalg.LinAlgError:
            w = mu / n

        # Normalize to unit leverage
        abs_sum = np.abs(w).sum()
        if abs_sum > 0:
            w = w / abs_sum

        return pd.Series(w, index=returns.columns)

    def _fallback_weights(self, signals: pd.DataFrame) -> pd.DataFrame:
        abs_sum = signals.abs().sum(axis=1).replace(0, 1.0)
        return signals.div(abs_sum, axis=0)
