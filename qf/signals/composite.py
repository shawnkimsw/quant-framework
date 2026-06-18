from __future__ import annotations

from typing import Any, Literal

import pandas as pd

from qf.core.signal import BaseSignal


class CompositeSignal(BaseSignal):
    def __init__(
        self,
        name: str = "composite",
        method: Literal["equal_weight", "weighted", "rank_average"] = "equal_weight",
        weights: list[float] | None = None,
        inputs: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, inputs=inputs or [], **kwargs)
        self.method = method
        self.weights = weights

    def compute(self, factors: dict[str, pd.DataFrame], **kwargs: Any) -> pd.DataFrame:
        signals = list(factors.values())
        if not signals:
            raise ValueError("CompositeSignal requires at least one input")

        if self.method == "equal_weight":
            return self.combine_equal_weight(signals)
        elif self.method == "weighted":
            if self.weights is None or len(self.weights) != len(signals):
                raise ValueError("weights must match the number of inputs")
            return self.combine_weighted(signals, self.weights)
        elif self.method == "rank_average":
            return self.combine_rank_average(signals)
        else:
            raise ValueError(f"unknown combination method: {self.method}")
