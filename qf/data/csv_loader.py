from __future__ import annotations

from pathlib import Path

import pandas as pd

from qf.core.config import DataConfig
from qf.data.base import BaseDataLoader


class CSVDataLoader(BaseDataLoader):
    def __init__(self) -> None:
        self._assets: list[str] = []

    def load(self, config: DataConfig) -> pd.DataFrame:
        params = config.params
        path = Path(params["path"])

        if path.is_dir():
            return self._load_directory(path, params)
        return self._load_single_file(path, params)

    def available_assets(self) -> list[str]:
        return self._assets

    def _load_directory(self, path: Path, params: dict) -> pd.DataFrame:
        date_col = params.get("date_column", "date")
        frames = {}

        for csv_file in sorted(path.glob("*.csv")):
            name = csv_file.stem
            df = pd.read_csv(csv_file, parse_dates=[date_col], index_col=date_col)
            df.columns = df.columns.str.lower()
            frames[name] = df

        self._assets = list(frames.keys())
        return self._build_panel(frames)

    def _load_single_file(self, path: Path, params: dict) -> pd.DataFrame:
        date_col = params.get("date_column", "date")
        asset_col = params.get("asset_column", "ticker")

        df = pd.read_csv(path, parse_dates=[date_col])
        df.columns = df.columns.str.lower()

        self._assets = sorted(df[asset_col].unique().tolist())
        frames = {
            name: group.set_index(date_col).drop(columns=[asset_col])
            for name, group in df.groupby(asset_col)
        }
        return self._build_panel(frames)

    @staticmethod
    def _build_panel(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
        close_frames = {}
        for name, df in frames.items():
            if "close" in df.columns:
                close_frames[name] = df["close"]

        if close_frames:
            return pd.DataFrame(close_frames).sort_index().ffill()

        return pd.concat(frames, axis=1).sort_index().ffill()
