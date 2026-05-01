# crypto-dl-trading

> **Leakage-safe ML/DL research platform for BTC/ETH time-series**
> with walk-forward validation and realistic backtesting.

A research pipeline demonstrating ML/DL methodology on crypto time-series — not a trading bot.
The goal is a reproducible, auditable system that proves methodological rigour, not profitability.

---

## Overview

| Dimension | Scope |
|-----------|-------|
| Assets | BTC/USDT + ETH/USDT |
| Timeframe | H1 (hourly) |
| Data | OHLCV via Binance (ccxt, public API) |
| Features | 3 families: momentum, volatility, volume |
| Labels | Direction · Triple-barrier · Realised volatility |
| Baselines | Buy & Hold · Donchian · MA Cross · RSI · LightGBM |
| DL models | LSTM (2-layer) · Transformer encoder |
| Validation | Walk-forward expanding (5+ folds), strict temporal split |
| Backtest | Event-driven engine, realistic costs (fees + slippage) |
| Tracking | MLflow (local) |
| Quality | ruff · mypy · pytest (coverage ≥ 80%) · anti-leakage audit |

---

## Architecture

```
crypto-dl-trading/
├── src/
│   ├── config/        # Paths, constants, costs, settings, logging
│   ├── data/          # OHLCV ingestion (ccxt), cleaning, loaders
│   ├── features/      # Momentum, volatility, volume + audit
│   ├── labels/        # Direction, triple-barrier, realised vol
│   ├── models/        # Baselines (BH, rules, LightGBM) · LSTM · Transformer · Ensemble
│   ├── backtest/      # Event-driven engine, fees, slippage, metrics, reporting
│   ├── validation/    # Temporal splits, walk-forward
│   └── tracking/      # MLflow utilities
├── scripts/           # CLI entry points (fetch, train, report…)
├── notebooks/         # EDA and demo notebooks
├── configs/           # YAML configs for models and datasets
├── reports/           # HTML reports, equity charts
└── tests/             # pytest unit + integration tests
```

**Three non-negotiable rules:**

1. **Zero leakage** — every feature at time `t` uses only data strictly before `t`. `src/features/audit.py` verifies this at every build.
2. **Costs on day one** — no metric is shown gross. All results are net of fees + slippage.
3. **Forced baseline comparison** — every model is compared to Buy & Hold and LightGBM.

---

## Quickstart

**Requirements:** Python 3.11, [`uv`](https://docs.astral.sh/uv/)

```bash
# 1. Install dependencies
uv sync --all-groups

# 2. Verify installation
uv run python -c "import polars, torch, lightgbm, mlflow; print('OK')"

# 3. Fetch 1 month of BTC/USDT H1 (demo)
make dataset-demo

# 4. Run buy & hold demo — produces PNG + MLflow run
uv run python scripts/demo_buyhold.py
```

The demo produces:
- `reports/V1_demo_buyhold.png` — equity curve + drawdown chart
- An MLflow run in `mlruns/` (experiment `V1_demo`)

View MLflow UI:
```bash
uv run mlflow ui --backend-store-uri mlruns/
# → open http://localhost:5000
```

---

## Available commands

```bash
make help            # list all targets
make install         # uv sync --all-groups
make lint            # ruff check src/ tests/
make format          # ruff format src/ tests/
make type            # mypy src/
make test            # pytest tests/unit/
make test-cov        # pytest with coverage (≥ 80% required)
make clean           # remove caches and build artefacts
make dataset-demo    # fetch 1 month BTC H1 parquet
make audit           # anti-leakage audit on feature store
make features        # build full feature store
make report-baselines  # generate baselines HTML report
make report-final      # generate final V1 HTML report
```

---

## Tech stack

| Layer | Library |
|-------|---------|
| Language | Python 3.11 |
| Env management | uv |
| DataFrames | Polars (Pandas only where forced) |
| Deep Learning | PyTorch + PyTorch Lightning |
| ML baseline | LightGBM |
| Experiment tracking | MLflow |
| Logging | Loguru |
| Data validation | Pydantic / pydantic-settings |
| Exchange data | ccxt |
| Lint / format | ruff |
| Type checking | mypy |
| Testing | pytest + pytest-cov |
| CI | GitHub Actions |

---

## Project status

**V1 in progress** — Phase V1-P0 complete.

| Phase | Theme | Status |
|-------|-------|--------|
| V1-P0 | Setup, config, CI, demo pipeline | ✅ Done |
| V1-P1 | OHLCV ingestion, cleaning, labels, audit | ⏳ Next |
| V1-P2 | Backtest engine + baselines | — |
| V1-P3 | Feature store + LSTM + Transformer | — |
| V1-P4 | Walk-forward + final report | — |

See `CHANGELOG.md` for detailed progress.

---

## Limitations & honest assessment

- OHLCV-only features — no derivatives, on-chain, or macro data (V1 scope).
- 4 years of data on a single exchange.
- Classification labels, not calibrated probabilities.
- The crypto H1 market is likely efficient for OHLCV-only signals — weak performance is expected and documented, not hidden.
- This is a research platform, not a trading system.

---

## License

MIT
