from __future__ import annotations

import numpy as np
import pandas as pd


def compute_returns(prices: pd.DataFrame, method: str = "simple") -> pd.DataFrame:
    if method == "log":
        return np.log(prices / prices.shift(1))
    return prices.pct_change()


def align_data(dataframes: dict[str, pd.DataFrame]) -> pd.DataFrame:
    combined = pd.concat(dataframes.values(), axis=1, keys=dataframes.keys())
    return combined.sort_index().ffill()


def forward_fill_panel(df: pd.DataFrame, limit: int | None = None) -> pd.DataFrame:
    return df.ffill(limit=limit)


def drop_illiquid(
    df: pd.DataFrame, min_pct: float = 0.8
) -> pd.DataFrame:
    threshold = len(df) * min_pct
    valid_cols = df.columns[df.notna().sum() >= threshold]
    return df[valid_cols]
