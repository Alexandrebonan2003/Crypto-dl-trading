# crypto-dl-trading

> Leakage-safe ML/DL research platform for BTC/ETH time-series with realistic backtesting, causal feature engineering and walk-forward validation.

This repository is an end-to-end research platform for evaluating machine learning and deep learning models on crypto time-series. It is designed as a **CV-friendly ML/DL engineering project**: clean data pipelines, strict temporal validation, realistic backtesting, experiment tracking, feature-store generation, and honest reporting.

It is **not** presented as a profitable trading bot and does not provide financial advice.

---

## Why this project exists

Most trading ML projects fail because they optimize model complexity before validating the research pipeline. This project takes the opposite approach:

1. build reliable data ingestion;
2. prevent leakage;
3. define realistic labels;
4. compare against strong baselines;
5. backtest net of costs;
6. build causal feature stores;
7. train lightweight sequence models;
8. validate out-of-sample with walk-forward splits;
9. document results honestly.

The goal is to demonstrate rigorous ML/DL methodology on a noisy, non-stationary financial dataset.

---

## Current status

**V1 in progress — Phases V1-P0, V1-P1, V1-P2 and V1-P3 completed.**

| Phase | Theme | Status |
|---|---|---|
| V1-P0 | Project setup, config, CI, MLflow, demo pipeline | Done |
| V1-P1 | OHLCV ingestion, cleaning, labels, leakage audit, temporal splits, EDA | Done |
| V1-P2 | Event-driven backtest engine, costs, baselines, baseline report | Done |
| V1-P3 | Feature store, PyTorch datasets, LSTM, Transformer | Done |
| V1-P4 | Walk-forward final validation, final report, research report | In progress |

### Current validation status

| Check | Status |
|---|---|
| `make features` | Passing |
| `make audit` | Passing |
| `make lint` | Passing |
| `make type` | Passing |
| `make test` | 193/193 passing |
| Feature store | Generated for BTC/USDT and ETH/USDT |
| Leakage audit | No violations detected |

---

## Scope

| Dimension | V1 scope |
|---|---|
| Assets | BTC/USDT, ETH/USDT |
| Timeframe | H1 |
| Data source | Binance OHLCV via ccxt |
| Data coverage | 2021-01-01 to latest available date |
| Labels | Direction, triple barrier, realized volatility |
| Feature families | Momentum, volatility, volume |
| Baselines | Buy & Hold, Donchian, MA Cross, RSI, LightGBM |
| Deep learning models | 2-layer LSTM, lightweight Transformer encoder |
| Backtest | Custom event-driven engine |
| Costs | Fees + slippage integrated from day one |
| Validation | Strict temporal splits, walk-forward |
| Tracking | MLflow |
| Quality | ruff, mypy, pytest, CI |

Out of scope for V1:

- on-chain data;
- macro data;
- sentiment;
- TFT;
- auto-encoders;
- meta-labeling;
- paper trading;
- monitoring;
- reinforcement learning;
- real-money trading.

---

## Architecture

```text
crypto-dl-trading/
├── configs/                # YAML configs for datasets, models, backtests
├── data/                   # Local data, ignored by Git
├── notebooks/              # EDA and demo notebooks
├── reports/                # HTML reports and generated figures
├── scripts/                # CLI entry points
├── src/
│   ├── config/             # Paths, constants, costs, settings, logging
│   ├── data/               # Ingestion, cleaning, loaders
│   ├── features/           # Momentum, volatility, volume, pipeline, audit
│   ├── labels/             # Direction, triple-barrier, realized volatility labels
│   ├── models/             # Baselines, LSTM, Transformer, ensemble
│   ├── backtest/           # Orders, portfolio, engine, fees, slippage, metrics, reporting
│   ├── training/           # PyTorch datasets and temporal scaler
│   ├── validation/         # Temporal splits and walk-forward validation
│   └── tracking/           # MLflow utilities
└── tests/                  # Unit and integration tests
```

---

## Core engineering rules

### 1. Zero leakage

Every feature at time `t` must use only information available before or at `t`. No future values, centered rolling windows, or normalization fit on the full dataset.

### 2. Costs from day one

All reported performance is net of transaction costs and slippage. Gross-only metrics are treated as misleading.

### 3. Baseline-first methodology

Every future model must be compared against:

- Buy & Hold BTC;
- Buy & Hold ETH;
- rule-based baselines;
- LightGBM.

A deep learning model that does not beat LightGBM must be reported as such.

---

## Quickstart

Requirements:

- Python 3.11
- uv
- Git

Install dependencies:

```bash
uv sync --all-groups
```

Verify the environment:

```bash
uv run python -c "import polars, torch, lightgbm, mlflow; print('OK')"
```

Run quality checks:

```bash
make lint
make type
make test
```

Fetch demo data:

```bash
make dataset-demo
```

Run the buy & hold demo:

```bash
uv run python scripts/demo_buyhold.py
```

Build the real feature store:

```bash
make dataset
make features
make audit
```

Generate the baseline report:

```bash
make report-baselines
```

Open the report:

```bash
xdg-open reports/V1_baselines.html
```

Start MLflow UI:

```bash
uv run mlflow ui --backend-store-uri mlruns/
```

Then open:

```text
http://127.0.0.1:5000
```

---

## Available commands

```bash
make help                # list available targets
make install             # install dependencies with uv
make lint                # ruff check
make format              # ruff format
make type                # mypy
make test                # pytest unit tests
make test-cov            # pytest with coverage
make clean               # remove local caches
make dataset-demo        # fetch 1 month BTC/USDT H1
make dataset             # fetch/process real BTC+ETH H1 dataset
make features            # build feature store
make audit               # run leakage audit on feature store
make report-baselines    # generate baseline performance report
make report-final        # generate final V1 report
```

---

## Technical stack

| Layer | Tooling |
|---|---|
| Language | Python 3.11 |
| Environment | uv |
| DataFrames | Polars |
| ML baseline | LightGBM |
| Deep Learning | PyTorch, PyTorch Lightning |
| Experiment tracking | MLflow |
| Logging | Loguru |
| Config / validation | Pydantic, pydantic-settings |
| Exchange data | ccxt |
| Testing | pytest, pytest-cov |
| Linting / formatting | ruff |
| Type checking | mypy |
| CI | GitHub Actions |

---

## Data pipeline

The current V1 data pipeline supports:

1. OHLCV ingestion via Binance public API;
2. strict OHLCV schema validation;
3. UTC timestamp normalization;
4. duplicate timestamp detection;
5. gap detection;
6. parquet persistence;
7. label generation;
8. temporal splits;
9. EDA reporting.

Current real dataset check:

- BTC/USDT + ETH/USDT;
- H1 candles;
- 2021-01-01 to 2026-05-01;
- 46,711 hourly bars per asset;
- gap rate: 0.030%;
- no duplicate timestamps;
- monotonic time index.

---

## Feature store

The V1 feature store is built from OHLCV-only inputs and includes three causal feature families:

### Momentum

- multi-horizon log returns;
- MACD;
- momentum;
- price acceleration;
- distance from rolling highs/lows;
- time since rolling high.

### Volatility

- ATR;
- realized volatility;
- Parkinson volatility;
- Garman-Klass volatility;
- volatility-of-volatility;
- volatility regime flag;
- volatility term structure.

### Volume

- volume z-scores;
- OBV;
- VWAP deviation;
- volume clustering ratio;
- up-volume ratio.

Current generated feature store:

| Asset | Rows | Columns | Feature count |
|---|---:|---:|---:|
| BTC/USDT | 46,711 | 49 | 43 |
| ETH/USDT | 46,711 | 49 | 43 |

Feature store outputs:

```text
data/processed/feature_store/symbol=BTC_USDT/features.parquet
data/processed/feature_store/symbol=ETH_USDT/features.parquet
```

Leakage audit status:

```text
[PASS] time_monotonicity
[PASS] future_peek
[PASS] label_leakage
```

---

## Backtesting

The V1 backtest engine includes:

- event-driven simulation;
- order, fill, trade and portfolio abstractions;
- execution delay;
- fees;
- slippage;
- equity curve generation;
- drawdown calculation;
- performance metrics;
- HTML reporting.

A key implementation issue was identified and corrected during validation: portfolio equity must be computed as:

```text
equity = cash + sum(position_qty * mark_price)
```

not as:

```text
cash + unrealized_pnl
```

because the position notional has already been deducted from cash at entry.

This correction prevents impossible negative equity in spot long-only strategies and keeps drawdown bounded to realistic values.

---

## Latest baseline results

The baseline results are generated in:

```text
reports/V1_baselines.html
```

Current baseline sanity-check highlights:

| Strategy | Total Return | Sharpe | Max DD | Notes |
|---|---:|---:|---:|---|
| Buy & Hold BTC | +166.7% | 0.61 | 77.2% | Plausible crypto drawdown profile |
| Buy & Hold ETH | +209.6% | 0.66 | 81.4% | Higher return, higher drawdown |
| LightGBM BTC | -91.7% | -9.72 | 91.7% | Weak baseline after costs |
| LightGBM ETH | -91.1% | -5.74 | 92.2% | Weak baseline after costs |

The baseline results are intentionally conservative and net of costs. The current outcome is:

- Buy & Hold remains a strong baseline over the selected period.
- Simple rule-based strategies underperform heavily.
- LightGBM with current V1 basic features does not find a robust edge.
- This validates the need for stronger feature engineering, sequence models and careful walk-forward evaluation.

The project values methodological honesty over inflated backtest claims.

---

## Deep learning components

V1-P3 adds two lightweight sequence models:

### LSTM baseline

- 2-layer LSTM;
- LayerNorm;
- classification head;
- AdamW optimizer;
- cosine learning-rate schedule;
- PyTorch Lightning module.

### Temporal Transformer

- input projection;
- sinusoidal positional encoding;
- causal upper-triangular attention mask;
- attention pooling;
- weighted cross-entropy;
- AdamW + warmup + cosine decay.

The Transformer includes a dedicated causal mask test to ensure future time steps do not affect past predictions.

---

## Testing and quality

Current validation status:

- `make lint`: passing;
- `make type`: passing;
- `make test`: 193 tests passing;
- `make features`: passing;
- `make audit`: passing;
- baseline report: generated;
- data quality report: generated.

The project uses unit tests to validate:

- config and settings;
- MLflow utilities;
- equity calculations;
- OHLCV ingestion;
- cleaning and gap handling;
- labels;
- temporal splits;
- portfolio accounting;
- backtest engine behavior;
- metrics;
- baseline strategies;
- feature engineering;
- feature-store orchestration;
- leakage audit;
- PyTorch datasets;
- temporal scaling;
- LSTM forward/training behavior;
- Transformer causal masking.

---

## Roadmap

### Next: V1-P4 — Final validation and reporting

Planned next steps:

1. walk-forward production runner;
2. multi-seed ensemble;
3. final HTML report;
4. research report;
5. README polish and final cleanup.

### Later: V2 — Research extensions

Potential V2 extensions are intentionally excluded from V1:

- derivatives data;
- on-chain data;
- macro data;
- sentiment;
- risk management;
- paper trading;
- monitoring.

---

## Disclaimer

This repository is for research, education and portfolio demonstration only.

It does not provide financial advice, does not claim to produce a profitable trading strategy, and should not be used to trade real capital without extensive independent validation and paper trading.
