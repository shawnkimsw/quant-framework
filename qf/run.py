from __future__ import annotations

import sys
from pathlib import Path

from qf.backtest.engine import VectorizedBacktester
from qf.core.loader import load_config
from qf.core.pipeline import Pipeline
from qf.data.csv_loader import CSVDataLoader
from qf.data.utils import compute_returns


def _get_loader(source: str):
    if source == "csv":
        return CSVDataLoader()
    elif source == "yfinance":
        from qf.data.yfinance_loader import YFinanceDataLoader
        return YFinanceDataLoader()
    elif source == "ccxt":
        from qf.data.ccxt_loader import CCXTDataLoader
        return CCXTDataLoader()
    raise ValueError(f"unknown data source: {source}")


def run_strategy(config_path: str | Path):
    config = load_config(config_path)

    loader = _get_loader(config.data.source)
    prices = loader.load(config.data)

    pipeline = Pipeline(config)
    result = pipeline.run(prices)

    returns = compute_returns(prices).dropna()

    backtester = VectorizedBacktester(
        pipeline_result=result,
        returns=returns,
        config=config.backtest,
        risk_config=config.risk,
    )
    backtest_result = backtester.run()

    return backtest_result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m qf.run <config.yaml>")
        sys.exit(1)

    result = run_strategy(sys.argv[1])
    print(result.summary())
