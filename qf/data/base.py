from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from qf.core.config import DataConfig


class BaseDataLoader(ABC):
    @abstractmethod
    def load(self, config: DataConfig) -> pd.DataFrame:
        ...

    @abstractmethod
    def available_assets(self) -> list[str]:
        ...
