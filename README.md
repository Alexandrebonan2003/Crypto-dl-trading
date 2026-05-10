# crypto-dl-trading

> Leakage-safe ML/DL research platform for crypto time-series with realistic backtesting, multi-strategy validation, and opportunistic carry allocation.

This repository is an end-to-end research platform for evaluating machine learning, deep learning, and quant strategies on crypto time-series data. It is designed as a **CV-friendly ML/DL quant engineering project**: clean data pipelines, strict temporal validation, realistic backtesting, experiment tracking, feature-store generation, and honest reporting of both positive and negative results.

It is **not** a profitable trading bot and does not provide financial advice.

---

## Why this project exists

Most trading ML projects fail because they optimize model complexity before validating the research pipeline. This project takes the opposite approach:

1. build reliable data ingestion with anti-leakage auditing;
2. define realistic labels and cost models;
3. compare every model against strong baselines;
4. backtest net of all costs (fees + slippage + funding);
5. validate out-of-sample with walk-forward splits;
6. document results honestly — including negative results.

The goal is to demonstrate rigorous methodology on a noisy, non-stationary financial dataset.

---

## Current status

**V1 and V1.5 complete. V2 active — multi-strategy D1 with opportunistic funding carry.**

| Phase | Theme | Status |
|---|---|---|
| V1-P0 | Project setup, config, CI, MLflow, demo pipeline | Done |
| V1-P1 | OHLCV ingestion, cleaning, labels, leakage audit | Done |
| V1-P2 | Event-driven backtest engine, costs, baselines | Done |
| V1-P3 | Feature store, PyTorch datasets, LSTM, Transformer | Done |
| V1-P4 | Walk-forward validation, DL integration, final report | Done |
| V1.5 | Calibration, threshold tuning, vol sizing, funding features | Done |
| V2-P0 | D1 reformulation, perp engine, cost model, D1 baselines | Done |
| V2-P1 | Derivatives + macro + calendar ingestion, DVC pipeline | Done |
| V2-P2 | 7 feature families, V2 feature store (5 assets) | Done |
| V2-P3a | Directional ML (LGBM + meta-labeling) | Done — **NO-GO** |
| V2-P3b | Cross-sectional momentum (5 assets) | Done — **NO-GO** |
| V2-P3c | Funding carry (short perp + long spot) | Done — **CONDITIONAL GO** |
| V2-P4 | Robust validation: WF, Monte Carlo, regimes, stress | Done |
| V2-P5 | Portfolio allocator + risk overlay | Done |

---

## V2 strategy results summary

| Strategy | Walk-Forward Sharpe | Decision | Notes |
|---|---:|---|---|
| Directional ML D1 (BTC) | 0.00 | NO-GO | AUC ~0.62 on val, 0 profitable trades on test |
| Directional ML D1 (ETH) | 0.00 | NO-GO | Transfer failure val → test |
| Cross-sectional momentum | -0.19 (long-short) | NO-GO | Universe of 5 too small, short leg loses in bull |
| Funding carry BTC | **1.48** | CONDITIONAL GO | 10 trades / 5 years, MC FAIL (too few trades) |
| Funding carry ETH | **2.48** | CONDITIONAL GO | 13 trades / 5 years, MC FAIL (too few trades) |

### V2-P4 validation status (Funding Carry only)

| Validation | Result |
|---|---|
| Walk-forward 8 folds (BTC) | Median Sharpe 1.48 — PASS |
| Walk-forward 8 folds (ETH) | Median Sharpe 2.48 — PASS |
| Monte Carlo bootstrap | **FAIL** — P5 Sharpe < 0 (insufficient trade count) |
| Regime analysis (ETH) | PASS (3/5 regimes positive) |
| Regime analysis (BTC) | FAIL (2/5 regimes; inactivity in bear/latest) |
| Stress costs (9/10 scenarios) | PASS |
| Stress costs combo adverse | **FAIL** — fees×1.5 + slip×2 + basis 25bps + funding×0.75 → negative |
| Sensitivity ±10% hparams | PASS (13/13 stable) |
| Determinism (5 seeds) | PASS (rule-based, fully deterministic) |

**V2-P4 decision: CONDITIONAL GO — P3c Funding Carry only, as an opportunistic satellite position.**

The strategy is active only during high-funding bull regimes (2021, recovery 2024). It spends 60–80% of the time in cash, which is defensive by design, not a loss. The Monte Carlo failure reflects statistical insufficiency (10–13 trades over 5 years), not strategy unprofitability.

### V2-P5 allocator results

| Asset | Accepted trades | Net PnL | Return | Max DD | Median WF Sharpe |
|---|---:|---:|---:|---:|---:|
| BTC/USDT | 10 | +$229 | +2.3% | -0.21% | 1.48 |
| ETH/USDT | 13 | +$327 | +3.3% | -0.21% | 2.48 |

All P3c signals pass the overlay edge gate (0 rejections). The validated P3c thresholds (funding ≥ 0.00015, zscore ≥ 1.5) naturally satisfy the 50 bps minimum net edge requirement.

**V2-P5 gate: PASS.**

---

## V1 results (for reference)

The key V1 result: **OHLCV-only H1 features contain a weak statistical signal, but no tradable edge after realistic fees and slippage.**

| Strategy | Total Return | Sharpe | Max DD | Notes |
|---|---:|---:|---:|---|
| Buy & Hold BTC | ~+167% | ~0.6 | ~77% | Strong benchmark, high drawdown |
| Buy & Hold ETH | ~+210% | ~0.6 | ~81% | Strong benchmark, high drawdown |
| LightGBM BTC | Negative | < 0 | > 80% | Insufficient after costs |
| LightGBM ETH | Negative | < 0 | > 80% | Insufficient after costs |
| LSTM BTC | Negative | -1.77 | ~35% | AUC 0.58, not enough to cover 7.5 bps taker |
| Transformer BTC | Negative | -1.95 | ~44% | AUC 0.55, weaker signal |

---

## Honest assessment

**What works:**
- The infrastructure: end-to-end pipeline, anti-leakage audit, realistic backtest, walk-forward.
- P3c Funding Carry: statistically robust in bull/high-funding regimes. Sharpe 1.5–2.5 on WF folds.
- V2 feature store (7 families, 88+ features, 5 assets).

**What does not work:**
- OHLCV-only directional ML at H1 or D1: insufficient signal-to-cost ratio.
- Cross-sectional momentum with 5 assets: universe too small for cross-sectional diversification.
- Funding carry as an all-weather strategy: 0 trades in bear/range markets (60–80% of the time).
- The combined adverse stress scenario (fees×1.5 + slippage×2 + basis 25bps) turns P3c negative.

**What is explicitly not claimed:**
- The project does not claim a profitable real-money strategy.
- The Monte Carlo validation failure means we cannot statistically reject Sharpe=0 for P3c.
- Funding carry performance depends entirely on bull-market regime; it would not survive extended bear markets.

---

## Scope

### V1 scope

| Dimension | V1 |
|---|---|
| Assets | BTC/USDT, ETH/USDT |
| Timeframe | H1 |
| Data source | Binance OHLCV via ccxt |
| Coverage | 2021-01-01 to 2026-05-01 |
| Features | Momentum, volatility, volume (3 families) |
| Models | Buy & Hold, Donchian, MA Cross, RSI, LightGBM, LSTM, Transformer |

### V2 scope

| Dimension | V2 |
|---|---|
| Assets | BTC/USDT, ETH/USDT, SOL/USDT, BNB/USDT, AVAX/USDT |
| Timeframe | D1 |
| Instruments | Spot + perpetual futures |
| Data | OHLCV + funding rates + OI + LSR + macro (DXY/VIX/TNX) + calendar |
| Features | 7 families: momentum, volatility, volume, derivatives, cross-asset, regime, calendar |
| Strategies evaluated | Directional ML, cross-sectional momentum, funding carry |
| Active strategy | P3c Funding Carry (CONDITIONAL GO) |
| Allocator | Opportunistic — default 100% cash, allocates only on valid carry signals |
| Risk overlay | Edge gate (50 bps net min), basis guard, circuit breakers (daily/weekly/total DD) |

Out of scope (V2):
- Paper trading (not started — P6 not initiated)
- Real capital (explicitly out of scope)
- TFT, auto-encoders, on-chain data, sentiment
- V3 decisions

---

## Architecture

```text
crypto-dl-trading/
├── configs/                   # YAML configs for datasets, models, backtests, strategies
├── data/                      # Local data, ignored by Git
├── notebooks/                 # EDA and demo notebooks
├── reports/                   # HTML reports and generated figures
├── scripts/                   # CLI entry points
├── src/
│   ├── config/                # Paths, constants, costs, settings, logging
│   ├── data/                  # Ingestion (OHLCV, derivatives, macro, calendar), cleaning, loaders
│   ├── features/              # 7 families: momentum, volatility, volume, derivatives,
│   │                          #   cross_asset, regime, calendar + pipeline + audit
│   ├── labels/                # Direction, triple-barrier, cost-aware labels
│   ├── models/                # Baselines (BH, rules, LGBM), LSTM, Transformer,
│   │                          #   directional_lgbm, meta_labeling, ensemble
│   ├── strategies/            # base protocol, directional_ml, cross_sectional, funding_carry
│   ├── portfolio/             # opportunistic allocator, risk overlay
│   ├── backtest/              # spot engine, perp engine, cost model, metrics, reporting
│   ├── validation/            # splits, walk-forward, monte_carlo, regime_analysis
│   ├── risk/                  # vol sizing, stops, circuit breakers
│   ├── training/              # PyTorch datasets and temporal scaler
│   └── tracking/              # MLflow utilities
└── tests/                     # Unit and integration tests (500+ tests)
```

---

## Core engineering rules

### 1. Zero leakage

Every feature at time `t` uses only information available before or at `t`. No future values, centered rolling windows, or normalizations fit on the full dataset. Enforced by `make audit`.

### 2. Costs from day one

All reported performance is net of transaction costs and slippage. Gross-only metrics are treated as bugs.

### 3. Baseline-first methodology

Every strategy is compared against Buy & Hold and simple baselines before reporting results.

---

## Quickstart

Requirements: Python 3.11, uv, Git

```bash
uv sync --all-groups
uv run python -c "import polars, torch, lightgbm, mlflow; print('OK')"
```

Run quality checks:

```bash
make lint && make type && make test
```

Fetch demo data and run buy & hold demo:

```bash
make dataset-demo
uv run python scripts/demo_buyhold.py
```

Build the V2 dataset and feature store:

```bash
make dataset-v2
make features
make audit
```

Run the funding carry backtest (P3c validated parameters):

```bash
uv run python scripts/backtest_funding_carry.py
```

Run the V2-P5 allocator + risk overlay backtest:

```bash
uv run python scripts/backtest_p5_allocator.py
```

Generate reports:

```bash
uv run python scripts/generate_v2_p3c_report.py    # P3c funding carry
uv run python scripts/generate_v2_p4_report.py     # P4 full validation
uv run python scripts/generate_v2_p5_report.py     # P5 allocator + risk overlay
make report-final                                   # V1 final report
```

---

## Available commands

```bash
make help                     # list available targets
make install                  # install dependencies with uv
make lint                     # ruff check
make type                     # mypy
make test                     # pytest unit tests
make test-cov                 # pytest with coverage
make dataset-demo             # fetch 1 month BTC/USDT H1
make dataset                  # fetch/process real BTC+ETH H1 dataset
make dataset-v2               # fetch/process 5-asset D1 dataset with derivatives
make features                 # build feature store
make audit                    # run leakage audit on feature store
make train-lstm               # train LSTM baseline
make train-transformer        # train Transformer baseline
make report-baselines         # generate V1 baseline performance report
make report-final             # generate V1 final report
make backtest-funding-carry   # run P3c funding carry backtest
make report-v2-p3c            # generate P3c HTML report
```

---

## Technical stack

| Layer | Tooling |
|---|---|
| Language | Python 3.11 |
| Environment | uv |
| DataFrames | Polars |
| ML baselines | LightGBM |
| Deep Learning | PyTorch, PyTorch Lightning |
| Experiment tracking | MLflow |
| Logging | Loguru |
| Config / validation | Pydantic, pydantic-settings |
| Exchange data | ccxt, Binance fapi (httpx) |
| Macro data | yfinance |
| Reproducibility | DVC |
| Testing | pytest, pytest-cov |
| Linting / formatting | ruff |
| Type checking | mypy |
| CI | GitHub Actions |

---

## Testing and quality

Current validation status:

- `make lint`: passing (0 errors);
- `make type`: passing (0 errors, 90+ files);
- `make test`: 498+ tests passing;
- `make audit`: 0 leakage violations.

---

## Reports generated

| Report | Path | Description |
|---|---|---|
| V1 final | `reports/V1_final_report.html` | All V1 strategies compared |
| V1 research | `reports/V1_research_report.md` | Methodology, results, analysis |
| V2-P0 baselines | `reports/V2_p0_baselines.html` | D1 baselines, 5 assets |
| V2-P1 EDA | `reports/V2_p1_eda_enriched.html` | Enriched data quality |
| V2-P2 features | `reports/V2_p2_feature_audit.html` | 7-family feature audit |
| V2-P3a | `reports/V2_p3a_directional_ml.html` | Directional ML — NO-GO |
| V2-P3b | `reports/V2_p3b_cross_sectional.html` | Cross-sectional — NO-GO |
| V2-P3c | `reports/V2_p3c_funding_carry.html` | Funding carry — CONDITIONAL GO |
| V2-P4 | `reports/V2_p4_full_validation.html` | Full robust validation |
| V2-P5 | `reports/V2_p5_allocator_risk_overlay.html` | Allocator + risk overlay |

---

## Disclaimer

This repository is for research, education and portfolio demonstration only.

It does not provide financial advice, does not claim to produce a profitable trading strategy, and should not be used to trade real capital without extensive independent validation and paper trading. The Monte Carlo validation failure for the funding carry strategy means we cannot statistically confirm Sharpe > 0 at the 5th percentile, and the strategy's historical returns depend entirely on high-funding bull market regimes.
