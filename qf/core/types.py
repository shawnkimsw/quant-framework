from __future__ import annotations

from enum import Enum
from typing import TypeAlias

import pandas as pd

Returns: TypeAlias = pd.DataFrame
Weights: TypeAlias = pd.DataFrame
Prices: TypeAlias = pd.DataFrame
FactorMatrix: TypeAlias = pd.DataFrame
SignalMatrix: TypeAlias = pd.DataFrame


class Frequency(str, Enum):
    MINUTELY = "1min"
    FIVE_MIN = "5min"
    FIFTEEN_MIN = "15min"
    HOURLY = "1h"
    FOUR_HOUR = "4h"
    DAILY = "1d"
    WEEKLY = "1w"
