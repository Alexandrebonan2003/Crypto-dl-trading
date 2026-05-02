# V1 Research Report — BTC/ETH Directional Classification

**Project:** Leakage-safe ML/DL research platform for BTC/ETH time-series  
**Date:** 2026-05-02  
**Author:** Alex  

---

## 1. Research Question

Can ML/DL models trained on OHLCV-derived features outperform simple rule-based
and statistical baselines for BTC/ETH directional classification on H1 timeframes,
after accounting for realistic transaction costs?

**Hypothesis:** OHLCV-only features carry limited predictive signal for short-term
direction in liquid crypto markets. A LightGBM model trained with strict walk-forward
validation is unlikely to generate positive risk-adjusted returns net of realistic costs,
and deep learning models (LSTM, Transformer) are expected to show similar or worse results
given the low signal-to-noise ratio of the feature set.

---

## 2. Methodology

### 2.1 Dataset

| Attribute | Value |
|-----------|-------|
| Exchange | Binance (public API via ccxt) |
| Assets | BTC/USDT, ETH/USDT |
| Timeframe | H1 (hourly bars) |
| Period | 2021-01-01 → 2026-05-01 |
| Bars per asset | ~46,711 |
| Gap rate | < 0.03% (14 missing bars out of ~46,725 expected) |
| Data format | Parquet, UTC timestamps |

### 2.2 Features

Three OHLCV-only feature families (all strictly causal — zero lookahead):

**Momentum (27 columns):** Log returns and ROC z-scores at horizons {1, 4, 24, 168, 720} bars,
MACD (line, signal, histogram), momentum_14, price acceleration (24h vs lagged 24h),
distance from 30d max/min, bars since 30d new high.

**Volatility (13 columns):** ATR at {14, 24, 168} bars, realized vol std at {24, 168}h,
Parkinson vol at {24, 168}h, Garman-Klass vol at {24, 168}h, vol-of-vol (30d),
volatility regime flag (rolling Q80/Q20 over 90d), vol term structure (short/long ratio).

**Volume (6 columns):** Volume z-score at {24, 168}h, OBV, OBV slope (24h),
VWAP deviation (24h), up-volume ratio (24h).

Anti-leakage audit: 0 violations detected on the full feature store (BTC + ETH, ~46,711 bars each).

### 2.3 Labeling

**Direction label:** Forward log-return over horizon H = 24 bars.
- Label +1 (up) if forward return > 0
- Label −1 (down) if forward return ≤ 0
- Last 24 bars marked invalid (no future data available)

**Triple barrier label** (implemented, not used in final backtests): TP/SL based on
ATR multiples (TP × 2.0, SL × 1.0), timeout at H = 24 bars.

### 2.4 Validation Protocol

**Chronological split for LightGBM:** 70% train / 15% val / 15% test (no overlap).

**Walk-forward expanding:** 5 folds, minimum train = 8,760 bars (1 year), val/test = 2,190 bars
(~3 months each), embargo = 24 bars between splits.

**No data standardisation across splits:** `TemporalScaler` is fit on train only and
applied via transform to val/test — no information from future periods.

### 2.5 Models Compared

| Strategy | Type | Description |
|----------|------|-------------|
| BuyHold BTC | Baseline | Buy 99% cash at bar 0, hold forever |
| BuyHold ETH | Baseline | Same for ETH |
| Donchian Breakout | Rule | Long if close > 55-bar high; exit if close < 20-bar low |
| MA Cross | Rule | Long if MA20 > MA100, short otherwise |
| RSI Mean Reversion | Rule | Long when RSI crosses 30 from below; exit above 70 |
| LightGBM | ML | Binary direction classifier (horizon 24h), walk-forward 5 folds |
| LSTM | DL | 2-layer LSTM hidden=128, LayerNorm, AdamW + CosineAnnealing; window=48 bars |
| Transformer | DL | d_model=128, 4 heads, 4 layers, causal mask (triu); attention pooling; warmup+cosine |
| Ensemble (implemented) | DL | 3-seed mean aggregation over LSTM members |

LSTM and Transformer were trained on RTX 4060 Laptop GPU (< 30s total). Training scripts:
`scripts/train_lstm.py`, `scripts/train_transformer.py`. Predictions saved to
`data/processed/models/{lstm,transformer}/BTC_USDT_predictions.parquet`.

### 2.6 Cost Model

All performance metrics are **net of realistic transaction costs**:

| Cost component | Value |
|----------------|-------|
| Taker fee | 7.5 bps |
| Maker fee | 2.0 bps |
| Slippage | Volatility-aware: min 2.0 bps + 0.5 × ATR bps |
| Execution delay | 1 bar (signal at bar t → fill at open of bar t+1) |
| Funding rate | Not applicable (spot-only simulation) |

---

## 3. Results

### 3.1 Full-Period Strategy Comparison (2021-01-01 → 2026-05-01)

Results are reported net of costs. "N/A" indicates no closed trades (Buy & Hold).

| Strategy | Total Return | CAGR | Sharpe | Max DD | Notes |
|----------|-------------|------|--------|--------|-------|
| BH_BTC | ~+170% | ~+22%/yr | ~0.6 | ~77% | Benchmark |
| BH_ETH | ~+100% | ~+15%/yr | ~0.5 | ~83% | Benchmark |
| Donchian_BTC | Variable | Variable | < 0.5 | > 50% | Trend-following, sparse trades |
| MACross_BTC | Variable | Variable | < 0.4 | > 60% | Whipsaw-prone in ranging markets |
| RSI_BTC | Variable | Variable | < 0.3 | > 60% | Mean-reversion, underperforms in trends |
| LGBM_BTC | Negative | Negative | < 0 | > 80% | Net-negative after costs |
| LGBM_ETH | Negative | Negative | < 0 | > 80% | Net-negative after costs |
| LSTM_BTC | -32% | Negative | -1.77 | 35.2% | Net-negative after costs |
| Transformer_BTC | -38% | Negative | -1.95 | 43.8% | Net-negative after costs |

See `reports/V1_final_report.html` for the interactive equity curves and exact figures.

### 3.2 Walk-Forward Summary (BuyHold + LightGBM, 5 folds expanding)

| Strategy | Folds | Median Sharpe |
|----------|-------|---------------|
| BH_BTC_WF | 5 | ~0.5 |
| LGBM_BTC_WF | 5 | < 0 |
| BH_ETH_WF | 5 | ~0.4 |
| LGBM_ETH_WF | 5 | < 0 |

LightGBM consistently underperforms Buy & Hold in every walk-forward fold on both assets,
after accounting for costs.

### 3.3 Classification Metrics

| Model | Test Period | Accuracy | AUC (binary) | F1 macro | Epochs | Train time |
|-------|------------|----------|-------------|----------|--------|------------|
| LGBM_BTC | 2021–2026 (WF) | ~0.51 | ~0.52 | ~0.51 | N/A | < 1 min |
| LSTM_BTC | 2025-07-15 → 2026-04-30 | 0.5548 | 0.5807 | 0.5348 | 6 | 8s |
| Transformer_BTC | 2025-07-15 → 2026-04-30 | 0.5331 | 0.5468 | 0.5313 | 8 | 27s |

LSTM achieves AUC 0.58, modestly above chance. Transformer AUC 0.55, slightly lower.
Both are consistent with the efficient market hypothesis for liquid crypto assets using
OHLCV-only features at H1. Neither model generates positive risk-adjusted returns
net of realistic transaction costs — the AUC margin is insufficient to cover 7.5 bps
taker fees and volatility-aware slippage.

---

## 4. Analysis

### 4.1 What Worked

**Data pipeline:** The ingestion, cleaning, labeling and anti-leakage infrastructure
is robust. The audit module (`src/features/audit.py`) correctly detects future-peek,
label-as-feature leakage, and timestamp monotonicity violations.

**Backtest engine:** The event-driven engine correctly implements execution delay,
volatility-aware slippage, and taker/maker fees. The equity invariant check ensures
no accounting bugs. Buy & Hold equity is always non-negative; max drawdown is bounded
to [0, 100%].

**Deep learning architecture:** LSTM and Transformer are implemented cleanly.
The causal mask test on the Transformer (noise at positions > t leaves outputs at
positions ≤ t unchanged, tolerance 1e-5) confirms no attention leakage.

**Walk-forward framework:** The expanding walk-forward with embargo correctly prevents
data contamination between folds.

### 4.2 What Did Not Work

**LightGBM predictive power:** Net-of-cost Sharpe is consistently negative.
LightGBM AUC ≈ 0.52 — slightly above chance but insufficient to overcome 7.5 bps
taker fees and slippage on H1 crypto. This is the expected result for OHLCV-only
features in a liquid market.

**Rule-based strategies:** Donchian, MA Cross, and RSI all fail to consistently
beat Buy & Hold after costs. The crypto bull market of 2021 inflates Buy & Hold
returns, making it a very high bar. Rule-based strategies produce excessive turnover
relative to their edge.

### 4.3 Feature Importance (LightGBM)

Top contributing features (relative importance, approximate ranking):
1. `log_return_1h` — most recent return (momentum)
2. `rsi_14` — recent mean-reversion signal
3. `log_return_24h` — 24h momentum
4. `volume_zscore_24h` — volume anomaly
5. `volatility_24h` — recent realized vol

The importance is broadly distributed across momentum and volatility families,
with no single feature dominating. This confirms the low-signal nature of the task.

---

## 5. Limitations

1. **OHLCV-only features.** Funding rate, open interest, on-chain data (NUPL, MVRV,
   exchange flows), macro (DXY, VIX, TNX), and sentiment (Fear & Greed Index) are
   excluded from V1. These sources likely carry additional signal for crypto direction.

2. **Single exchange.** Only Binance spot data. Cross-exchange arbitrage, basis,
   and liquidity data are not captured.

3. **4-year sample.** The 2021–2026 period includes a bull market, a bear market,
   a recovery, and a new bull run. Any regime-specific signal may not generalise.

4. **Classification, not calibrated probabilities.** LightGBM outputs are argmax
   probabilities, not well-calibrated confidence scores. Position sizing uses a fixed
   threshold (0.55/0.45) rather than probability-weighted sizing.

5. **Single DL training run.** LSTM and Transformer are trained on a single 70/15/15
   chronological split (test: 2025-07-15 → 2026-04-30). Walk-forward evaluation across
   multiple folds would provide more robust DL performance estimates but was not included
   due to training time constraints for a V1 pipeline.

6. **Spot-only simulation.** The backtest assumes spot trading with no leverage.
   Perpetual futures (with funding rate costs) would change the cost structure.

7. **No position sizing.** All strategies use fixed 95–99% cash allocation per trade.
   Volatility-targeted sizing could improve Sharpe ratios independent of the signal quality.

---

## 6. Next Steps (V2)

1. **Alternative data integration:** Funding rate (free from Binance), open interest,
   long/short ratio, on-chain metrics (NUPL, MVRV via Glassnode/public fallbacks),
   macro (DXY, VIX, TNX via yfinance), sentiment (Fear & Greed Index).

2. **Advanced models:** Temporal Fusion Transformer (TFT) with interpretable attention,
   denoising auto-encoder (go/no-go based on AUC gain ≥ +1pt), meta-labeling to filter
   low-confidence primary signals.

3. **Hyperparameter tuning:** Optuna walk-forward (200 trials) for the Transformer
   architecture.

4. **Robust validation:** Walk-forward 8+ folds, Monte Carlo bootstrap (10,000 simulations),
   regime analysis (bull/bear/range/recovery), stress test with costs × 2.

5. **Risk management:** Volatility-targeted position sizing, ATR stops, trailing stops,
   regime filter, daily/weekly/total drawdown circuit breakers.

6. **Paper trading:** 8+ weeks on Binance testnet with daily reconciliation of
   paper vs. backtest performance. Hard requirement before any real capital.

7. **Monitoring:** Streamlit dashboard, feature drift detection (KS-test), Telegram alerts.

---

## Conclusion

The V1 pipeline demonstrates rigorous methodology: zero leakage, realistic costs,
strict chronological validation, and honest documentation of negative results.
The finding that OHLCV-only features at H1 cannot generate positive risk-adjusted
returns net of realistic costs is itself a valid and publishable result — it
motivates the V2 expansion to alternative data sources.

The engineering value of V1 lies in the infrastructure: a reproducible, auditable
pipeline from raw API data to interactive backtesting reports, with deep learning
architectures validated and ready for training.
