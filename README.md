# Quantitative Trading Framework

A config-driven framework for systematic strategy research with vectorized backtesting, composable signal pipelines, and structural lookahead prevention.

## Motivation

Most open-source backtesting libraries conflate strategy logic with execution mechanics, making it difficult to iterate on ideas without touching infrastructure code. This framework enforces a clean separation: strategies are defined entirely in YAML configuration files, while the execution pipeline handles data flow, warmup cascading, risk management, and performance measurement automatically.

The design prioritizes correctness over speed — lookahead bias is prevented structurally at two levels (factor computation and weight application), not by convention.

## Architecture

```
    YAML Config
        │
        ▼
  ┌──────────────────────────────────────────────────┐
  │                   Pipeline                        │
  │                                                   │
  │   Prices ──► Factor Layer ──► Signal Layer ──► Portfolio Layer
  │              (vectorized)     (composable DAG)    (constrained)
  │                                                   │
  │   Lookahead Guard:           Warmup Cascade:      │
  │   factor.eod=True            auto-computed from   │
  │   shifts output by 1 bar     full dependency DAG  │
  └──────────────────────────────────────────────────┘
        │
        ▼
  ┌──────────────────────────────────────────────────┐
  │              Vectorized Backtester                │
  │                                                   │
  │   weights.shift(1) * returns   (no lookahead)    │
  │   - turnover = |Δw|                               │
  │   - costs = turnover × (tc_bps + slip_bps)       │
  │   - equity = capital × Π(1 + r_net)              │
  └──────────────────────────────────────────────────┘
        │
        ▼
  Performance Metrics (Sharpe, Sortino, Calmar, MaxDD, VaR, CVaR, ...)
```

## Key Design Decisions

- **Structural lookahead prevention.** `BaseFactor` with `eod=True` shifts output by one period. The backtester applies weights with a one-bar lag (`weights.shift(1)`). These two mechanisms together make it structurally impossible for a correctly implemented factor to use future information.

- **Composable signal DAG.** Signals declare their inputs explicitly. A signal can consume factors or other signals, enabling arbitrary composition (e.g., momentum rank → threshold → composite blend). The pipeline resolves the dependency graph via topological sort.

- **Automatic warmup cascading.** Each module declares its own warmup requirement. The pipeline computes total warmup by traversing the dependency DAG. The backtester strips warmup periods from results automatically.

- **Pydantic config validation.** Strategy configs are validated at load time — type checking, input reference resolution, and cycle detection all happen before any computation.

- **`@abstractmethod` + `@final` contract.** Subclasses implement `compute()`; callers use `run()`. The `run()` method is `@final` and enforces warmup checks, output type validation, and the eod shift. No way to bypass the contract.

## Built-in Components

### Factors
| Factor | Description | Key Parameter |
|--------|-------------|---------------|
| `MomentumFactor` | Rolling return over lookback period | `lookback` |
| `MeanReversionFactor` | Z-score deviation from rolling mean | `window` |
| `VolatilityFactor` | Rolling realized volatility | `window` |

### Signals
| Signal | Description | Key Parameter |
|--------|-------------|---------------|
| `ThresholdSignal` | Binary long/short from factor thresholds | `upper`, `lower` |
| `CrossSectionalRankSignal` | Top/bottom percentile long/short | `long_pct`, `short_pct` |
| `CompositeSignal` | Multi-signal fusion (equal, weighted, rank) | `method`, `weights` |

### Portfolios
| Portfolio | Description | Key Parameter |
|-----------|-------------|---------------|
| `EqualWeightPortfolio` | Equal allocation across active assets | — |
| `SignalWeightPortfolio` | Proportional to signal magnitude | `target_leverage` |
| `MeanVariancePortfolio` | Markowitz optimization with Ledoit-Wolf shrinkage | `cov_window`, `risk_aversion` |

### Performance Metrics
Sharpe, Sortino, Calmar, Max Drawdown, Max Drawdown Duration, Win Rate, Profit Factor, Skewness, Kurtosis, VaR (95%), CVaR (95%), Turnover, Net Sharpe (after costs).

## Installation

```bash
git clone https://github.com/SWShawnKim/quant-framework.git
cd quant-framework
pip install -e ".[dev]"
```

## Quick Start

### Python API

```python
import numpy as np
import pandas as pd

from qf.factors.momentum import MomentumFactor
from qf.signals.rank import CrossSectionalRankSignal
from qf.portfolio.equal_weight import EqualWeightPortfolio
from qf.backtest.engine import VectorizedBacktester
from qf.backtest.metrics import compute_metrics
from qf.core.config import BacktestConfig
from qf.core.pipeline import PipelineResult
from qf.data.utils import compute_returns

# Synthetic price data
dates = pd.date_range("2018-01-01", periods=1000, freq="B")
prices = pd.DataFrame(
    100 * np.exp(np.cumsum(np.random.randn(1000, 5) * 0.01, axis=0)),
    index=dates,
    columns=["AAPL", "MSFT", "GOOG", "AMZN", "META"],
)

# Factor → Signal → Portfolio
factor = MomentumFactor(lookback=63, eod=True)
signal = CrossSectionalRankSignal(long_pct=0.2, short_pct=0.2, inputs=["mom"])
portfolio = EqualWeightPortfolio(inputs=["sig"])

factor_values = factor.run(prices)
signal_values = signal.run({"mom": factor_values})
weights = portfolio.run(signal_values)

# Backtest
returns = compute_returns(prices).dropna()
result = PipelineResult(weights=weights, warmup_periods=64)
bt = VectorizedBacktester(result, returns, BacktestConfig(transaction_cost_bps=5))
output = bt.run()
print(output.summary())
```

### YAML-driven (zero code)

```yaml
# configs/momentum_example.yaml
name: momentum_long_short

data:
  source: csv
  params:
    path: data/prices/
  frequency: 1d

factors:
  - name: mom_21d
    module: qf.factors.momentum
    class_name: MomentumFactor
    params:
      lookback: 21
    warmup: 21

signals:
  - name: mom_signal
    module: qf.signals.rank
    class_name: CrossSectionalRankSignal
    params: { long_pct: 0.2, short_pct: 0.2 }
    inputs: [mom_21d]

portfolio:
  name: equal_weight
  module: qf.portfolio.equal_weight
  class_name: EqualWeightPortfolio
  inputs: [mom_signal]

backtest:
  transaction_cost_bps: 5
  slippage_bps: 2

risk:
  max_position_pct: 0.2
  max_leverage: 1.0
```

```bash
python -m qf.run configs/momentum_example.yaml
```

## Testing

```bash
pytest tests/ -v
```

78 tests covering: config validation, base class contracts, factor lookahead prevention, signal composition, portfolio normalization, backtest engine correctness, and all performance metric calculations.

## Project Structure

```
qf/
├── core/
│   ├── base.py          # BaseModule ABC with @final run()
│   ├── config.py        # Pydantic config schemas with DAG validation
│   ├── factor.py        # BaseFactor with structural lookahead prevention
│   ├── signal.py        # BaseSignal with composable combinators
│   ├── portfolio.py     # BasePortfolio with weight normalization
│   ├── pipeline.py      # Pipeline orchestrator with topological sort
│   ├── loader.py        # YAML config loader
│   ├── registry.py      # Dynamic module resolution and caching
│   └── types.py         # Type aliases
├── factors/
│   ├── momentum.py      # Rolling return factor
│   ├── mean_reversion.py # Z-score deviation factor
│   └── volatility.py    # Realized volatility factor
├── signals/
│   ├── threshold.py     # Binary threshold signal
│   ├── rank.py          # Cross-sectional rank signal
│   └── composite.py     # Multi-signal fusion
├── portfolio/
│   ├── equal_weight.py  # Equal allocation
│   ├── signal_weight.py # Signal-proportional weights
│   └── mean_variance.py # Markowitz with Ledoit-Wolf shrinkage
├── backtest/
│   ├── engine.py        # Vectorized backtester
│   ├── metrics.py       # 15+ performance metrics
│   └── result.py        # BacktestResult with summary formatting
├── risk/
│   └── limits.py        # Position, leverage, and drawdown controls
├── data/
│   ├── base.py          # BaseDataLoader ABC
│   ├── csv_loader.py    # CSV file/directory loader
│   └── utils.py         # Returns, alignment, forward-fill utilities
└── run.py               # CLI entry point
tests/
├── test_base.py         # Base class contract tests
├── test_config.py       # Config validation and cycle detection
├── test_registry.py     # Module resolution tests
├── test_factors.py      # Factor output shapes and properties
├── test_signals.py      # Signal value ranges and composition
├── test_portfolio.py    # Weight normalization tests
├── test_pipeline.py     # End-to-end pipeline integration
├── test_engine.py       # Backtest correctness (costs, warmup, lag)
├── test_metrics.py      # Metric calculations against known values
├── test_risk.py         # Risk limit enforcement
└── test_data.py         # Data utility tests
configs/
├── momentum_example.yaml
└── composite_signal_example.yaml
```

## License

MIT
