from __future__ import annotations

from typing import Any

import pandas as pd

from qf.core.signal import BaseSignal


class ThresholdSignal(BaseSignal):
    def __init__(
        self,
        name: str = "threshold",
        upper: float = 0.0,
        lower: float = 0.0,
        inputs: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, inputs=inputs or [], **kwargs)
        self.upper = upper
        self.lower = lower

    def compute(self, factors: dict[str, pd.DataFrame], **kwargs: Any) -> pd.DataFrame:
        if len(factors) != 1:
            raise ValueError("ThresholdSignal expects exactly one input factor")
        factor = next(iter(factors.values()))

        signal = pd.DataFrame(0.0, index=factor.index, columns=factor.columns)
        signal[factor > self.upper] = 1.0
        signal[factor < self.lower] = -1.0
        return signal
