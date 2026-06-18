from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from qf.core.portfolio import BasePortfolio


class EqualWeightPortfolio(BasePortfolio):
    def __init__(self, name: str = "equal_weight", **kwargs: Any) -> None:
        super().__init__(name=name, **kwargs)

    def compute(self, signals: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
        active = (signals != 0).astype(float)
        n_active = active.sum(axis=1).replace(0, 1.0)
        weights = np.sign(signals).div(n_active, axis=0)
        return weights
