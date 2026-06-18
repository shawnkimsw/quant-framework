from __future__ import annotations

from typing import Any

import pandas as pd

from qf.core.signal import BaseSignal


class CrossSectionalRankSignal(BaseSignal):
    def __init__(
        self,
        name: str = "xs_rank",
        long_pct: float = 0.2,
        short_pct: float = 0.2,
        inputs: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, inputs=inputs or [], **kwargs)
        self.long_pct = long_pct
        self.short_pct = short_pct

    def compute(self, factors: dict[str, pd.DataFrame], **kwargs: Any) -> pd.DataFrame:
        if len(factors) != 1:
            raise ValueError("CrossSectionalRankSignal expects exactly one input")
        factor = next(iter(factors.values()))

        ranks = factor.rank(axis=1, pct=True)

        signal = pd.DataFrame(0.0, index=ranks.index, columns=ranks.columns)
        signal[ranks >= (1 - self.long_pct)] = 1.0
        signal[ranks <= self.short_pct] = -1.0
        return signal
