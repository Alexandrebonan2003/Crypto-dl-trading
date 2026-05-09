# code_plan_v2.md

# Plan de code V2 — Multi-stratégie D1, paper trading prolongé

> **Version :** V2 amendée post-V1.5. Ce document remplace intégralement l'ancien
> `code_plan_v2.md` orienté H1 + TFT + on-chain.
>
> Ce document étend le backlog V1/V1.5. Il ne modifie pas les modules V1 existants
> sauf pour y ajouter des points d'extension. L'architecture V1 reste utilisable.
> Chaque tâche V2 suppose que toutes les gates V1 sont passées (état actuel : V1.5
> livré, repo stable, 205 tests passing).

---

## 1. Conventions héritées

Toutes les conventions V1 s'appliquent (stack, style, reproductibilité, 3 règles
intangibles : zéro leakage, coûts dès le jour 1, baseline-first).

**Ajouts V2 :**

- **DVC** pour la reproductibilité du pipeline data complet (`dvc.yaml` + `params.yaml`)
- **Optuna** pour le tuning walk-forward (max 100 trials, pas 200)
- **websockets** + **aiohttp** pour le paper trading
- **python-telegram-bot** pour les alertes
- **streamlit** pour le dashboard
- **tags MVP / ENRICH** sur chaque tâche (cf. execution_plan_v2.md)
- **tests/integration/** étendu pour stratégies et paper

**Stack supprimé du plan V2 initial :**

- pytorch-forecasting (TFT) — coupé
- glassnode-python (on-chain) — coupé
- vaderSentiment (FGI) — coupé

---

## 2. Extensions de l'arborescence V1

```
crypto-dl-trading/
├── configs/
│   ├── datasets/
│   │   ├── feature_store_v1.yaml        # V1 — inchangé
│   │   └── feature_store_v2.yaml        # V2
│   ├── models/
│   │   ├── lstm_v1.yaml                 # V1 — inchangé
│   │   ├── transformer_v1.yaml          # V1 — inchangé
│   │   ├── directional_lgbm_v2.yaml     # V2
│   │   ├── meta_labeler_v2.yaml         # V2
│   │   └── lstm_d1_v2.yaml              # V2 [ENRICH]
│   ├── strategies/                      # V2 — nouveau
│   │   ├── directional_ml_v2.yaml
│   │   ├── cross_sectional_v2.yaml
│   │   └── funding_carry_v2.yaml
│   ├── tuning/
│   │   └── lgbm_search_v2.yaml          # V2
│   └── backtests/
│       ├── default.yaml                 # V1 — inchangé
│       ├── d1_default.yaml              # V2
│       ├── d1_maker_only.yaml           # V2
│       └── stress_costs_v2.yaml         # V2
├── data/
│   ├── raw/
│   │   ├── ohlcv/                       # V1 + ajout 5 actifs
│   │   ├── derivatives/                 # V2
│   │   └── macro/                       # V2
│   ├── processed/
│   │   ├── ohlcv_d1/                    # V2
│   │   └── feature_store/               # V1+V2 même structure
│   ├── external/
│   │   └── calendar.yaml                # V2
│   └── live/                            # V2 — paper trading data
├── docs/
│   ├── runbook_paper.md                 # V2
│   └── runbook_retrain.md               # V2 [ENRICH]
├── reports/
│   ├── audit/                           # V1+V2
│   ├── paper/                           # V2
│   ├── V2_p0_baselines.html             # V2
│   ├── V2_p1_eda_enriched.html          # V2
│   ├── V2_p2_feature_audit.html         # V2
│   ├── V2_p3a_directional_ml.html       # V2
│   ├── V2_p3b_cross_sectional.html      # V2
│   ├── V2_p3c_funding_carry.html        # V2
│   ├── V2_p4_full_validation.html       # V2
│   ├── V2_p5_portfolio_ablation.html    # V2
│   └── V2_stress_costs.md               # V2
├── scripts/
│   ├── fetch_ohlcv_multi.py             # V2 (extension V1)
│   ├── resample_to_d1.py                # V2
│   ├── fetch_derivatives.py             # V2
│   ├── fetch_macro.py                   # V2
│   ├── train_directional_ml.py          # V2
│   ├── train_meta_labeler.py            # V2
│   ├── backtest_cross_sectional.py      # V2
│   ├── backtest_funding_carry.py        # V2
│   ├── backtest_portfolio.py            # V2
│   ├── tune_lgbm.py                     # V2
│   ├── stress_costs.py                  # V2
│   ├── sensitivity_analysis.py          # V2
│   ├── determinism_test.py              # V2
│   ├── generate_v2_report.py            # V2
│   ├── run_ws_consumer.py               # V2
│   ├── run_inference.py                 # V2
│   ├── run_paper_executor.py            # V2
│   └── retrain_quarterly.py             # V2 [ENRICH]
├── src/
│   ├── data/
│   │   ├── ingestion/
│   │   │   ├── ccxt_ohlcv.py            # V1 — étendu pour 5 actifs
│   │   │   ├── derivatives.py           # V2
│   │   │   └── macro.py                 # V2
│   │   ├── resample.py                  # V2
│   │   └── ...
│   ├── features/
│   │   ├── basic.py                     # V1 — inchangé
│   │   ├── momentum.py                  # V1 — étendu D1 horizons
│   │   ├── volatility.py                # V1 — recalibré D1
│   │   ├── volume.py                    # V1 — recalibré D1
│   │   ├── derivatives.py               # V2
│   │   ├── cross_asset.py               # V2
│   │   ├── regime.py                    # V2
│   │   ├── calendar.py                  # V2
│   │   ├── pipeline.py                  # V1 — étendu (familles via config)
│   │   └── audit.py                     # V1 — inchangé
│   ├── labels/
│   │   ├── direction.py                 # V1 — inchangé
│   │   ├── triple_barrier.py            # V1 — inchangé
│   │   └── triple_barrier_cost_aware.py # V2
│   ├── models/
│   │   ├── baselines/                   # V1 — inchangé
│   │   ├── lstm/                        # V1 — inchangé
│   │   ├── transformer/                 # V1 — inchangé
│   │   ├── directional_lgbm/            # V2
│   │   │   ├── __init__.py
│   │   │   ├── classifier.py
│   │   │   └── train.py
│   │   ├── meta_labeling/               # V2
│   │   │   ├── __init__.py
│   │   │   ├── meta.py
│   │   │   └── train.py
│   │   └── ensemble.py                  # V1 étendu V2
│   ├── strategies/                      # V2 — nouveau
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── directional_ml/
│   │   │   ├── __init__.py
│   │   │   ├── classifier.py
│   │   │   ├── meta_labeler.py
│   │   │   └── strategy.py
│   │   ├── cross_sectional/
│   │   │   ├── __init__.py
│   │   │   ├── universe.py
│   │   │   ├── ranker.py
│   │   │   ├── rebalancer.py
│   │   │   └── strategy.py
│   │   └── funding_carry/
│   │       ├── __init__.py
│   │       ├── signal.py
│   │       ├── perp_spot_pair.py
│   │       └── strategy.py
│   ├── portfolio/                       # V2 — nouveau
│   │   ├── __init__.py
│   │   ├── allocator.py
│   │   └── risk_overlay.py
│   ├── training/
│   │   ├── datasets.py                  # V1 — inchangé
│   │   ├── losses.py                    # V2
│   │   └── tuning.py                    # V2
│   ├── backtest/
│   │   ├── engine.py                    # V1 — inchangé
│   │   ├── perp_engine.py               # V2
│   │   ├── multi_strategy_engine.py     # V2
│   │   ├── cost_model.py                # V1 — étendu V2
│   │   └── ...
│   ├── validation/
│   │   ├── splits.py                    # V1 — inchangé
│   │   ├── walk_forward.py              # V1 — inchangé
│   │   ├── monte_carlo.py               # V2
│   │   └── regime_analysis.py           # V2
│   ├── risk/                            # V2 — nouveau (allégé vs V2 initial)
│   │   ├── __init__.py
│   │   ├── sizing.py
│   │   ├── stops.py
│   │   └── circuit_breakers.py
│   ├── paper/                           # V2 — nouveau
│   │   ├── __init__.py
│   │   ├── websocket.py
│   │   ├── inference.py
│   │   ├── executor.py
│   │   └── reconciliation.py
│   ├── monitoring/                      # V2 — nouveau
│   │   ├── __init__.py
│   │   ├── dashboard.py
│   │   ├── drift.py
│   │   └── alerts.py
│   └── tracking/
│       └── mlflow_utils.py              # V1 — inchangé
├── dvc.yaml                             # V2
├── params.yaml                          # V2
└── ...                                  # V1 files inchangés
```

---

## 3. Backlog V2 — tâche par tâche

Chaque tâche est marquée [MVP] (essentiel pour la gate) ou [ENRICH] (à faire si
temps restant). Les tâches sont numérotées de 01 à 35.

---

### Phase V2-P0 — Reformulation D1 + cost model étendu

---

#### TASK-V2-01 [MVP] — Extension ingestion à 5 actifs

**Prérequis :** V1.5 stable, repo propre.
**Fichiers à modifier :** `src/data/ingestion/ccxt_ohlcv.py`, `scripts/fetch_ohlcv_multi.py`.
**Fichiers à créer :** `tests/unit/data/ingestion/test_multi_asset.py`.

**Objectif :** étendre l'ingestion V1 (BTC + ETH) à 5 actifs (BTC, ETH, SOL, BNB, AVAX),
spot et perpetual futures USDT-M, avec début de période adaptatif par actif.

```python
ASSETS_V2 = {
    "BTC/USDT": {"spot_start": "2021-01-01", "perp_start": "2021-01-01"},
    "ETH/USDT": {"spot_start": "2021-01-01", "perp_start": "2021-01-01"},
    "SOL/USDT": {"spot_start": "2021-01-01", "perp_start": "2021-09-08"},
    "BNB/USDT": {"spot_start": "2021-01-01", "perp_start": "2021-02-08"},
    "AVAX/USDT": {"spot_start": "2021-01-01", "perp_start": "2021-09-23"},
}

async def fetch_ohlcv_for_asset(symbol: str, market_type: Literal["spot", "perp"],
                                  start: datetime, end: datetime) -> pl.DataFrame: ...
```

**Tests :** mocked ccxt, validation des dates de début, pagination correcte.
**Lien V1 :** réutilise `OHLCVCleaner`, `OHLCVValidator`.

---

#### TASK-V2-02 [MVP] — Resampling H1 → D1 et H1 → H4 causal

**Prérequis :** TASK-V2-01.
**Fichiers à créer :** `src/data/resample.py`, `scripts/resample_to_d1.py`,
`tests/unit/data/test_resample.py`.

```python
def resample_to_d1(df_h1: pl.DataFrame, tz: str = "UTC") -> pl.DataFrame:
    """OHLC: open=first, high=max, low=min, close=last.
    Volume: sum.
    Truncate to UTC midnight boundaries.
    Drop incomplete trailing day."""

def resample_to_h4(df_h1: pl.DataFrame, anchor: Literal["UTC_00", "UTC_08"] = "UTC_00") -> pl.DataFrame:
    """Same logic, 4-hour buckets aligned on anchor."""
```

**Tests critiques :**
- `test_resample_d1_no_lookahead` : la valeur du jour D ne dépend que des H1 ≤ fin du jour D
- `test_resample_d1_volume_sum` : volume D1 = somme volumes H1 du jour
- `test_resample_d1_drop_partial_day` : si data H1 s'arrête à 12:00, le jour est dropped

**Lien V1 :** sortie compatible `OHLCVValidator` V1.

---

#### TASK-V2-03 [MVP] — Cost model perp + extension V1

**Prérequis :** TASK-V2-02.
**Fichiers à modifier :** `src/backtest/cost_model.py`.
**Fichiers à créer :** `tests/unit/backtest/test_cost_model_perp.py`.

```python
@dataclass
class PerpCostModel:
    taker_bps: float = 4.0          # Binance USDT-M perp
    maker_bps: float = 2.0
    slippage_bps_base: float = 1.0
    slippage_atr_multiplier: float = 0.3
    funding_interval_hours: int = 8

    def compute_funding_cost(
        self, position_notional: float, funding_rate: float, side: OrderSide,
    ) -> float:
        """Cost = -position_notional * funding_rate (sign convention: longs pay
        positive funding to shorts). Applied every 8h while position open."""

    def compute_total_cost(
        self, fill_price: float, qty: float, side: OrderSide, atr: float,
        is_maker: bool = False,
    ) -> CostBreakdown: ...
```

**Tests :**
- `test_funding_long_pays_when_positive` : long position + positive funding → cost > 0
- `test_funding_short_receives_when_positive` : short + positive → cost < 0 (gain)
- `test_funding_cumulative_30d` : sur 30 jours, total = sum funding × notional (référence)
- `test_perp_cost_vs_spot_cost` : perp taker (4 bps) < spot taker (7.5 bps)

**Lien V1 :** réutilise `CostBreakdown` V1, `SlippageModel` V1.

---

#### TASK-V2-04 [MVP] — Moteur backtest perp

**Prérequis :** TASK-V2-03.
**Fichiers à créer :** `src/backtest/perp_engine.py`,
`tests/unit/backtest/test_perp_engine.py`.

```python
class PerpBacktestEngine:
    """Event-driven engine for perpetual futures.
    Differences vs V1 spot engine:
    - Position can be negative (short)
    - Funding cost applied every 8h (00:00, 08:00, 16:00 UTC)
    - Mark price separate from last trade price
    - Liquidation check: if equity < maintenance_margin → forced close
    - Leverage tracked per position
    """

    def __init__(self, cost_model: PerpCostModel, max_leverage: float = 3.0,
                 maintenance_margin_pct: float = 0.005): ...

    def step(self, ts: datetime, market_data: MarketData,
             funding_rate: float | None) -> StepResult: ...
```

**Tests critiques :**
- `test_short_perp_pnl_when_price_drops` : prix baisse → short gagne
- `test_funding_applied_every_8h` : 1 jour de hold = 3 funding events
- `test_liquidation_triggers` : equity < maintenance margin → position fermée
- `test_funding_rate_zero_no_cost` : funding=0 → pas d'impact

---

#### TASK-V2-05 [MVP] — Triple barrière cost-aware

**Prérequis :** TASK-V2-04.
**Fichiers à créer :** `src/labels/triple_barrier_cost_aware.py`,
`tests/unit/labels/test_triple_barrier_cost_aware.py`.

```python
def triple_barrier_cost_aware(
    df: pl.DataFrame,
    horizon_bars: int = 5,         # 5 days for D1
    atr_window: int = 14,
    tp_atr_mult: float = 2.5,
    sl_atr_mult: float = 1.5,
    cost_floor_bps: float = 60.0,  # 3x round-trip = 60 bps
    side: Literal["long", "short", "auto"] = "auto",
) -> pl.DataFrame:
    """For each bar t:
    1. Compute TP_t = entry * (1 + max(tp_atr_mult * atr_t, cost_floor)) if long
    2. Compute SL_t = entry * (1 - sl_atr_mult * atr_t) if long
    3. Look forward H bars: which barrier hit first?
    4. Label: +1 if TP hit, -1 if SL hit, 0 if timeout
    Cost floor ensures TP > 3x round-trip cost — labels are economically meaningful."""
```

**Tests :**
- `test_label_distribution_d1` : labels +1 ~25-35%, -1 ~25-35%, 0 ~30-50%
- `test_no_lookahead` : label at t depends only on bars > t
- `test_cost_floor_active` : si ATR très faible, TP = entry × (1 + cost_floor)
- `test_short_side_symmetric` : labels symétriques short vs long

---

#### TASK-V2-06 [MVP] — Baselines D1 et notebook V2_p0

**Prérequis :** TASK-V2-05.
**Fichiers à créer :** `notebooks/V2_p0_baselines_d1.ipynb`,
`scripts/generate_v2_p0_report.py`, `reports/V2_p0_baselines.html`.

Baselines D1 à benchmarker sur 5 actifs :

```python
BASELINES_D1 = [
    "BuyHold",
    "Momentum_30d",                  # long if return_30d > 0
    "MeanReversion_RSI14_D1",        # long if RSI14 < 30, exit > 70
    "MACross_50_200_D1",
    "Donchian_55_20_D1",
]
```

**Critères :** chaque baseline a Sharpe net documenté par actif sur la période complète.

---

### Phase V2-P1 — Données enrichies focused

---

#### TASK-V2-07 [MVP] — Ingestion dérivés Binance (5 actifs)

**Prérequis :** Gate V2-P0.
**Fichiers à créer :** `src/data/ingestion/derivatives.py`,
`scripts/fetch_derivatives.py`, `tests/unit/data/ingestion/test_derivatives.py`.

```python
class BinanceDerivativesFetcher:
    """Public endpoints fapi.binance.com, no API key required.
    Rate limit: 20 req/s. Use httpx.AsyncClient."""

    async def fetch_funding_rate(
        self, symbol: str, since: datetime, until: datetime,
    ) -> pl.DataFrame:
        """Endpoint: /fapi/v1/fundingRate
        Returns (ts, funding_rate, mark_price). 8h granularity natively."""

    async def fetch_open_interest_hist(
        self, symbol: str, period: str = "1d", since: datetime = ..., until: datetime = ...,
    ) -> pl.DataFrame:
        """/futures/data/openInterestHist
        Returns (ts, open_interest, open_interest_value_usd)."""

    async def fetch_long_short_ratio(
        self, symbol: str, period: str = "1d", since: datetime = ..., until: datetime = ...,
    ) -> pl.DataFrame:
        """/futures/data/globalLongShortAccountRatio
        Returns (ts, long_short_ratio, long_account, short_account)."""

async def fetch_all_derivatives_v2(
    symbols: list[str], since: datetime, until: datetime,
) -> dict[str, dict[str, pl.DataFrame]]:
    """Orchestrate funding + OI + LSR for all 5 assets in parallel.
    Returns nested dict: {symbol: {metric: df}}."""
```

**Tests :** respx mock httpx, pagination, retry, alignement temporel D1.

**Stockage :** `data/raw/derivatives/{symbol}_{metric}.parquet`.

---

#### TASK-V2-08 [MVP] — Ingestion macro (DXY, TNX, VIX)

**Prérequis :** TASK-V2-07.
**Fichiers à créer :** `src/data/ingestion/macro.py`, `scripts/fetch_macro.py`,
`tests/unit/data/ingestion/test_macro.py`.

```python
MACRO_TICKERS = {
    "DXY": "DX-Y.NYB",
    "TNX": "^TNX",
    "VIX": "^VIX",
}

class YahooFinanceFetcher:
    """yfinance with retry exponential and local cache.
    Handles weekends/holidays via forward-fill with _ffill_age_hours."""

    def fetch_series(self, ticker: str, since: datetime, until: datetime) -> pl.DataFrame:
        """Returns (ts daily, close, _ffill_age_hours).
        Markets close weekends → ffill to D1 with max_age 80h."""
```

**Tests :** mock yfinance, ffill validation, weekend handling.

---

#### TASK-V2-09 [MVP] — Calendrier événements

**Prérequis :** TASK-V2-08.
**Fichiers à créer :** `data/external/calendar.yaml`,
`src/data/ingestion/calendar.py`, `tests/unit/data/ingestion/test_calendar.py`.

```yaml
# data/external/calendar.yaml
fomc_dates:
  - 2021-01-27
  - 2021-03-17
  # ... up to scheduled dates 2026
btc_halvings:
  - {date: 2020-05-11, name: "third_halving"}
  - {date: 2024-04-20, name: "fourth_halving"}
  - {date: 2028-04-15, name: "fifth_halving_estimated"}
eth_major_upgrades:
  - {date: 2022-09-15, name: "Merge"}
  - {date: 2023-04-12, name: "Shanghai"}
  - {date: 2024-03-13, name: "Dencun"}
```

```python
def load_calendar_events() -> CalendarEvents: ...

@dataclass
class CalendarEvents:
    fomc_dates: list[date]
    btc_halvings: list[dict]
    eth_major_upgrades: list[dict]
```

---

#### TASK-V2-10 [MVP] — Pipeline DVC complet

**Prérequis :** TASK-V2-09.
**Fichiers à créer :** `dvc.yaml`, `params.yaml`.

```yaml
# dvc.yaml
stages:
  fetch_ohlcv_multi:
    cmd: uv run python scripts/fetch_ohlcv_multi.py --config params.yaml
    deps: [src/data/ingestion/ccxt_ohlcv.py]
    outs: [data/raw/ohlcv/]

  resample_d1:
    cmd: uv run python scripts/resample_to_d1.py
    deps: [data/raw/ohlcv/, src/data/resample.py]
    outs: [data/processed/ohlcv_d1/]

  fetch_derivatives:
    cmd: uv run python scripts/fetch_derivatives.py
    deps: [src/data/ingestion/derivatives.py]
    outs: [data/raw/derivatives/]

  fetch_macro:
    cmd: uv run python scripts/fetch_macro.py
    deps: [src/data/ingestion/macro.py]
    outs: [data/raw/macro/]

  generate_labels_d1:
    cmd: uv run python scripts/generate_labels_d1.py
    deps: [data/processed/ohlcv_d1/, src/labels/]
    outs: [data/processed/labels_d1/]

  build_features_v2:
    cmd: uv run python scripts/build_features_v2.py
    deps:
      - data/processed/ohlcv_d1/
      - data/raw/derivatives/
      - data/raw/macro/
      - src/features/
      - configs/datasets/feature_store_v2.yaml
    outs: [data/processed/feature_store/]

  audit_v2:
    cmd: uv run python -m src.features.audit
    deps: [data/processed/feature_store/]
```

```yaml
# params.yaml
fetch:
  symbols: [BTC/USDT, ETH/USDT, SOL/USDT, BNB/USDT, AVAX/USDT]
  market_types: [spot, perp]
  timeframes: [1h, 1d]
  start_date: '2021-01-01'
clean:
  max_ffill_hours_macro: 80
  max_ffill_hours_derivatives: 24
labels_d1:
  horizons_bars: [5, 10]
  triple_barrier_tp_atr_mult: 2.5
  triple_barrier_sl_atr_mult: 1.5
  cost_floor_bps: 60.0
features_v2:
  enabled_families: [momentum, volatility, volume, derivatives, cross_asset, regime, calendar]
```

**Cible Makefile :** `make dataset-v2` → `dvc repro` + `make audit`.

**Tests :** `tests/integration/test_dvc_pipeline_v2.py` — `dvc repro` sur config mini (3 mois, 2 symboles).

---

### Phase V2-P2 — Features ciblées

---

#### TASK-V2-11 [MVP] — Features dérivés

**Prérequis :** Gate V2-P1.
**Fichiers à créer :** `src/features/derivatives.py`, `tests/unit/features/test_derivatives.py`.

```python
def compute_derivatives_features(
    df_ohlcv_d1: pl.DataFrame, df_funding: pl.DataFrame,
    df_oi: pl.DataFrame, df_lsr: pl.DataFrame,
) -> pl.DataFrame:
    """Returns:
    - funding_rate (current, ffilled)
    - funding_rate_zscore_7d, funding_rate_zscore_30d
    - funding_rate_cumulative_7d, funding_rate_cumulative_30d
    - funding_regime (1 if zscore > 1, -1 if < -1, 0 else)
    - open_interest_pct_change_1d, open_interest_pct_change_7d
    - oi_zscore_30d
    - long_short_ratio
    - long_short_ratio_zscore_14d
    - crowding_flag (1 if lsr > 2.5, -1 if < 0.6, 0)
    - basis_spot_perp (perp_close / spot_close - 1)
    - deriv_data_age_hours (max ffill ages at t)"""
```

**Tests :** causalité (zscores rolling utilisent uniquement t-N..t-1),
quantiles causaux, crowding bounds, basis formula.

---

#### TASK-V2-12 [MVP] — Features cross-asset

**Prérequis :** TASK-V2-11.
**Fichiers à créer :** `src/features/cross_asset.py`,
`tests/unit/features/test_cross_asset.py`.

```python
def compute_cross_asset_features(
    df_assets: dict[str, pl.DataFrame],   # 5 OHLCV D1
    df_macro: pl.DataFrame,
    pivot: str = "BTC/USDT",
) -> pl.DataFrame:
    """For each non-pivot asset X:
    - X_BTC_ratio
    - X_BTC_ratio_zscore_30d
    - X_BTC_correlation_rolling_30d (on log returns)
    - X_BTC_beta_30d

    Macro correlations (anchor = BTC):
    - btc_dxy_corr_30d, btc_dxy_corr_90d
    - btc_vix_corr_30d
    - btc_tnx_corr_30d

    Cross dispersion:
    - cross_section_dispersion_7d (std of returns across 5 assets)"""
```

**Tests :** causalité, corrélations stables, dispersion non-négative.

---

#### TASK-V2-13 [MVP] — Features régime

**Prérequis :** TASK-V2-12.
**Fichiers à créer :** `src/features/regime.py`, `tests/unit/features/test_regime.py`.

```python
def compute_regime_features(df_ohlcv_d1: pl.DataFrame) -> pl.DataFrame:
    """Returns:
    - adx_14
    - trend_strength (adx normalized 0-1)
    - bull_bear_ma_regime (1 if close > MA_200d, -1 else)
    - volatility_regime (1 low, 2 medium, 3 high — quantiles rolling 180d)
    - hurst_exponent_30d (DFA estimator)
    - regime_label: deterministic rules → {trend_up, trend_down, range, high_vol_shock}
        trend_up:        adx > 25 AND close > MA200d
        trend_down:      adx > 25 AND close < MA200d
        high_vol_shock:  vol_regime == 3 AND |return_5d| > 2*atr
        range:           else"""
```

**Tests :** causalité, ADX vs reference (TA-Lib), regime_label exhaustivité.

---

#### TASK-V2-14 [MVP] — Features calendrier

**Prérequis :** TASK-V2-13.
**Fichiers à créer :** `src/features/calendar.py`, `tests/unit/features/test_calendar.py`.

```python
def compute_calendar_features(df: pl.DataFrame, calendar: CalendarEvents) -> pl.DataFrame:
    """Returns:
    - day_of_week_sin, day_of_week_cos
    - day_of_month_sin, day_of_month_cos
    - month_of_year_sin, month_of_year_cos
    - is_weekend (1/0, applies even D1 due to crypto 24/7)
    - days_to_next_fomc, days_since_last_fomc
    - days_to_next_btc_halving, days_since_last_btc_halving
    - is_month_end, is_quarter_end, is_year_end"""
```

**Tests :** sin/cos cyclic boundary, distances FOMC croissantes/décroissantes correctes.

---

#### TASK-V2-15 [MVP] — Mise à jour feature store V2

**Prérequis :** TASK-V2-14.
**Fichiers à modifier :** `src/features/pipeline.py`,
`configs/datasets/feature_store_v2.yaml`.

```yaml
# configs/datasets/feature_store_v2.yaml
families:
  - momentum     # V1 réutilisé, horizons D1: [1, 7, 14, 30, 90]
  - volatility   # V1, ATR/Parkinson/GK D1
  - volume       # V1, recalibré D1
  - derivatives  # V2 nouveau
  - cross_asset  # V2 nouveau
  - regime       # V2 nouveau
  - calendar     # V2 nouveau

assets: [BTC/USDT, ETH/USDT, SOL/USDT, BNB/USDT, AVAX/USDT]
timeframe: 1d
output_partitioning: [symbol, year]
```

Étendre `FeatureStoreBuilder` pour gérer cross-asset (besoin des 5 dataframes en même
temps pour calculer les ratios).

**Tests :** `tests/integration/test_feature_store_v2.py` — build complet, audit 0.

---

#### TASK-V2-16 [ENRICH] — Feature selection automatisée

**Prérequis :** TASK-V2-15.
**Fichiers à créer :** `scripts/feature_selection.py`, `reports/V2_p2_feature_selection.md`.

LGBM importance + VIF + corrélation matrix. Filtre features avec |corr| > 0.95
ou VIF > 10. Documente top 20 features par stratégie.

---

### Phase V2-P3a — Stratégie directional ML D1

---

#### TASK-V2-17 [MVP] — Strategy base protocol

**Prérequis :** Gate V2-P2.
**Fichiers à créer :** `src/strategies/base.py`, `tests/unit/strategies/test_base.py`.

```python
class Strategy(Protocol):
    """Common interface for all V2 strategies."""

    name: str
    instrument_type: Literal["spot", "perp", "spot_perp_pair"]

    def generate_signals(
        self, features: pl.DataFrame, ts: datetime,
    ) -> list[Signal]:
        """Returns list of Signal(symbol, side, confidence, metadata)."""

    def required_features(self) -> list[str]: ...

@dataclass
class Signal:
    symbol: str
    side: Literal["long", "short", "flat"]
    confidence: float  # [0, 1]
    metadata: dict
    timestamp: datetime
```

---

#### TASK-V2-18 [MVP] — Directional LGBM 3-classes

**Prérequis :** TASK-V2-17.
**Fichiers à créer :** `src/models/directional_lgbm/classifier.py`,
`src/models/directional_lgbm/train.py`, `tests/unit/models/test_directional_lgbm.py`.

```python
class DirectionalLGBM:
    """3-class classifier: long_edge / no_trade / short_edge.
    Trained on triple_barrier_cost_aware labels.
    Class weights inversely proportional to frequency."""

    def __init__(self, params: dict, abstention_threshold: float = 0.55): ...

    def fit(self, X_train: pl.DataFrame, y_train: pl.Series,
            X_val: pl.DataFrame, y_val: pl.Series) -> None: ...

    def predict_proba(self, X: pl.DataFrame) -> np.ndarray:  # (N, 3)
        """Returns probabilities for [short, no_trade, long]."""

    def predict_with_abstention(self, X: pl.DataFrame) -> pl.DataFrame:
        """Returns DataFrame(signal: -1/0/+1, confidence: max prob).
        signal=0 (abstain) if max_prob < abstention_threshold."""
```

**Tests :** 3-class output, abstention enforced, class weights effective.

---

#### TASK-V2-19 [MVP] — Meta-labeler

**Prérequis :** TASK-V2-18.
**Fichiers à créer :** `src/models/meta_labeling/meta.py`,
`src/models/meta_labeling/train.py`, `tests/unit/models/test_meta_labeling.py`.

```python
def generate_meta_labels(
    primary_signals: pl.DataFrame,    # signal: -1/0/+1, confidence
    realized_returns: pl.Series,
    transaction_cost_bps: float,
) -> pl.Series:
    """For each non-zero primary signal, meta_label = 1 if
    sign(signal) * realized_return - cost > 0, else 0."""

class MetaLabeler:
    """LightGBM binary classifier on:
    features = X_primary + primary_proba_max + regime + funding_zscore + vol_regime
    label = generate_meta_labels(...)"""

    def fit(self, X_meta: pl.DataFrame, y_meta: pl.Series) -> None: ...

    def predict_filter(
        self, primary_signal: pl.DataFrame, X_meta: pl.DataFrame,
        meta_threshold: float = 0.55,
    ) -> pl.DataFrame:
        """Returns final_signal: -1/0/+1 with abstention reinforced."""
```

**Tests :** `test_meta_labels_match_manual`, `test_meta_filter_reduces_trades`,
`test_meta_no_double_negative` (jamais de signal qui passe alors que primary=0).

**Attendu :** -30% trades vs primary, +10-20% précision sur trades restants.

---

#### TASK-V2-20 [MVP] — Strategy directional ML

**Prérequis :** TASK-V2-19.
**Fichiers à créer :** `src/strategies/directional_ml/strategy.py`,
`scripts/train_directional_ml.py`, `tests/unit/strategies/test_directional_ml.py`,
`tests/integration/test_directional_ml_walkforward.py`.

```python
class DirectionalMLStrategy:
    """Strategy wrapper: LGBM primary → MetaLabeler → final signal.
    Training: walk-forward with proper temporal split per fold.
    Inference: load latest fitted models per asset."""

    def __init__(
        self, config: DirectionalMLConfig,
        primary_models: dict[str, DirectionalLGBM],
        meta_labelers: dict[str, MetaLabeler],
    ): ...

    def generate_signals(self, features: pl.DataFrame, ts: datetime) -> list[Signal]: ...
```

**Walk-forward script :**
- 8 folds expanding, embargo 5 bars (D1)
- Per fold per asset: train primary, train meta on val OOS, evaluate on test
- Aggregate metrics: Sharpe net, trades count, precision, hit rate

**Critère de gate V2-P3a :**
- Sharpe WF médian > 0.8 net BTC + ETH minimum
- 30-80 trades/an/actif
- Précision OOS > 55%

---

#### TASK-V2-21 [ENRICH] — LSTM D1 + ensemble

**Prérequis :** TASK-V2-20.
**Fichiers à créer :** `configs/models/lstm_d1_v2.yaml`,
`src/models/ensemble.py` extension.

LSTM D1 simple (1-layer, hidden=64, window=30 jours).
Ensemble = moyenne pondérée probas LGBM + LSTM.

**Si Sharpe LGBM seul > 0.8 et LSTM n'apporte rien → skip cet ENRICH.**

---

### Phase V2-P3b — Stratégie cross-sectional momentum

---

#### TASK-V2-22 [MVP] — Universe filter

**Prérequis :** Gate V2-P3a.
**Fichiers à créer :** `src/strategies/cross_sectional/universe.py`,
`tests/unit/strategies/cross_sectional/test_universe.py`.

```python
class LiquidityFilter:
    """Filter assets based on rolling liquidity criteria."""

    def __init__(self, min_volume_usd_30d: float = 50_000_000,
                 min_history_days: int = 90): ...

    def filter(self, df_assets: dict[str, pl.DataFrame], ts: datetime) -> list[str]:
        """Returns subset of assets eligible at ts.
        Uses ONLY data ≤ ts (causal)."""
```

**Tests :** causalité, exclusion correcte SOL/AVAX en début 2021.

---

#### TASK-V2-23 [MVP] — Momentum ranker

**Prérequis :** TASK-V2-22.
**Fichiers à créer :** `src/strategies/cross_sectional/ranker.py`,
`tests/unit/strategies/cross_sectional/test_ranker.py`.

```python
@dataclass
class MomentumRankerConfig:
    horizons_d: list[int] = (7, 14, 30)
    horizon_weights: list[float] = (0.3, 0.4, 0.3)
    vol_adjust: bool = True
    vol_window_d: int = 30

class MomentumRanker:
    def rank(self, df_assets: dict[str, pl.DataFrame], ts: datetime,
             eligible_universe: list[str]) -> pl.DataFrame:
        """Returns DataFrame(symbol, score, rank) sorted by score desc.
        Score = weighted z-score of returns across horizons,
        optionally normalized by realized vol."""
```

**Tests :** ranker stable, vol-adjustment réduit l'impact d'un actif sur-volatil.

---

#### TASK-V2-24 [MVP] — Strategy cross-sectional

**Prérequis :** TASK-V2-23.
**Fichiers à créer :** `src/strategies/cross_sectional/strategy.py`,
`scripts/backtest_cross_sectional.py`, `tests/integration/test_cross_sectional_walkforward.py`.

```python
class CrossSectionalMomentumStrategy:
    """Weekly rebalance Monday 00:00 UTC.
    Long top N, short bottom N, equal-weight per leg.
    Skip if score_top - score_bottom < min_dispersion."""

    def __init__(
        self, config: CrossSectionalConfig,
        universe_filter: LiquidityFilter,
        ranker: MomentumRanker,
    ): ...

    def generate_signals(self, features: pl.DataFrame, ts: datetime) -> list[Signal]:
        """Only emits signals on Monday 00:00 UTC. Otherwise []."""
```

**Critère de gate V2-P3b :**
- Sharpe WF médian > 0.8 net
- MaxDD < 25%
- Beta vs BTC < 0.3

---

### Phase V2-P3c — Stratégie funding carry

---

#### TASK-V2-25 [MVP] — Funding signal

**Prérequis :** Gate V2-P3b.
**Fichiers à créer :** `src/strategies/funding_carry/signal.py`,
`tests/unit/strategies/funding_carry/test_signal.py`.

```python
@dataclass
class FundingCarrySignal:
    enter: bool
    exit: bool
    symbol: str
    funding_rate: float
    funding_zscore: float
    annualized_funding: float

class FundingCarrySignalGenerator:
    def __init__(
        self, entry_funding_threshold: float = 0.005,    # 8h funding rate
        entry_zscore_threshold: float = 1.0,
        exit_funding_threshold: float = 0.0,
        exit_zscore_threshold: float = 0.0,
        max_hold_days: int = 21,
    ): ...

    def generate(self, df_funding: pl.DataFrame, ts: datetime,
                 in_position: bool, days_in_position: int) -> FundingCarrySignal: ...
```

**Tests :** entry/exit bounds, time stop, no entry while in position.

---

#### TASK-V2-26 [MVP] — Perp/spot pair manager

**Prérequis :** TASK-V2-25.
**Fichiers à créer :** `src/strategies/funding_carry/perp_spot_pair.py`,
`tests/unit/strategies/funding_carry/test_perp_spot_pair.py`.

```python
class PerpSpotPair:
    """Manages a delta-neutral pair: short perp + long spot.
    Tracks both legs, computes net PnL = funding_received + spot_pnl + perp_pnl."""

    def open(self, symbol: str, notional_usd: float, perp_leverage: float = 1.5) -> list[Order]: ...
    def close(self) -> list[Order]: ...
    def check_basis_divergence(self, spot_price: float, perp_price: float,
                                threshold_pct: float = 0.01) -> bool: ...
    def compute_net_pnl(self, current_state: PairState) -> float: ...
```

**Tests :** delta neutrality (qty_spot = qty_perp), basis divergence detection.

---

#### TASK-V2-27 [MVP] — Strategy funding carry

**Prérequis :** TASK-V2-26.
**Fichiers à créer :** `src/strategies/funding_carry/strategy.py`,
`scripts/backtest_funding_carry.py`, `tests/integration/test_funding_carry_backtest.py`.

```python
class FundingCarryStrategy:
    """Orchestrates signal generation + pair management for BTC + ETH initially.
    Daily check: should we enter? Should we exit?
    Risk: max 30% capital per pair, leverage 1.5x perp, daily DD stop -3%."""

    def __init__(self, signal_gen: FundingCarrySignalGenerator,
                 pair_manager_factory: Callable, max_pairs: int = 2): ...
```

**Critère de gate V2-P3c :**
- Sharpe WF médian > 1.0 net BTC + ETH
- Funding cumulé positif ≥ 80% trades
- Beta vs BTC < 0.1

---

### Phase V2-P4 — Validation robuste

---

#### TASK-V2-28 [MVP] — Monte Carlo

**Prérequis :** Gate V2-P3c.
**Fichiers à créer :** `src/validation/monte_carlo.py`,
`tests/unit/validation/test_monte_carlo.py`.

```python
def bootstrap_trade_sequence(
    trades: list[Trade], n_simulations: int = 10000, seed: int = 42,
) -> list[pl.DataFrame]:
    """Resample trades with replacement, rebuild equity curves."""

def block_bootstrap_returns(
    returns: np.ndarray, block_size: int = 5, n_simulations: int = 10000,
) -> np.ndarray:
    """Preserve local autocorrelation. block_size=5 for D1 (~weekly)."""

@dataclass
class BootstrapReport:
    sharpe_distribution: np.ndarray
    maxdd_distribution: np.ndarray
    quantiles: dict[str, float]
    prob_sharpe_gt_0: float
    prob_sharpe_gt_1: float
```

**Gate criterion:** 5th percentile Sharpe > 0 par stratégie.

---

#### TASK-V2-29 [MVP] — Régime analysis

**Prérequis :** TASK-V2-28.
**Fichiers à créer :** `src/validation/regime_analysis.py`,
`tests/unit/validation/test_regime_analysis.py`.

```python
REGIME_DEFS = {
    "bull_2020_2021": ("2020-10-01", "2021-11-30"),
    "bear_2022":      ("2022-01-01", "2022-12-31"),
    "range_2023":     ("2023-01-01", "2023-10-31"),
    "recovery_2024":  ("2023-11-01", "latest"),
}

def evaluate_by_regime(
    result: BacktestResult, regime_defs: dict,
) -> dict[str, PerformanceReport]: ...
```

**Criterion:** Sharpe > 0 in ≥ 3/4 régimes par stratégie.

---

#### TASK-V2-30 [MVP] — Stress costs + sensibilité + déterminisme

**Prérequis :** TASK-V2-29.
**Fichiers à créer :** `scripts/stress_costs.py`, `scripts/sensitivity_analysis.py`,
`scripts/determinism_test.py`, `reports/V2_stress_costs.md`,
`reports/V2_sensitivity.md`, `reports/V2_determinism.md`.

**Stress costs :** baseline, frais × 1.5, frais × 2, slippage × 2,
combo frais × 1.5 + slippage × 1.5, funding × 2 (carry only).

**Sensibilité :** pour chaque hparam clé, ± 10%. Flag rouge si Sharpe chute > 30%.

**Déterminisme :** 5 seeds [42, 1, 7, 1337, 2024]. Std/médiane < 25%.

---

#### TASK-V2-31 [MVP] — Rapport V2 validation consolidé

**Prérequis :** TASK-V2-30.
**Fichiers à créer :** `scripts/generate_v2_validation_report.py`,
`reports/V2_p4_full_validation.html`.

HTML avec : résumé go/no-go, WF expanding par stratégie, Monte Carlo, régimes,
stress coûts, sensibilité, déterminisme. Décision finale par stratégie : go paper / no-go.

---

### Phase V2-P5 — Portfolio allocator + risk overlay

---

#### TASK-V2-32 [MVP] — Sizing + stops + circuit breakers

**Prérequis :** Gate V2-P4.
**Fichiers à créer :** `src/risk/sizing.py`, `src/risk/stops.py`,
`src/risk/circuit_breakers.py`, tests associés.

```python
def vol_target_position_size(
    equity: float, target_vol_annual: float, realized_vol_annual: float,
    max_risk_per_trade_pct: float = 1.5, max_leverage: float = 2.0,
) -> float: ...

def confidence_modulation(
    prob: float, neutral_band: tuple[float, float] = (0.45, 0.55),
    max_scale: float = 1.0,
) -> float: ...

def atr_stop_loss(entry_price: float, atr: float, mult: float = 2.5,
                   side: OrderSide = ...) -> float: ...

class CircuitBreakers:
    """Daily DD > 4% → no new entries 24h.
    Weekly DD > 10% → halt 1 week.
    Total DD from peak > 25% → full halt, manual reset."""
    def check(self, portfolio: Portfolio, ts: datetime) -> HaltDecision: ...
```

**Tests :** sur crashs historiques (mai 2021, FTX nov 2022).

---

#### TASK-V2-33 [MVP] — Portfolio allocator

**Prérequis :** TASK-V2-32.
**Fichiers à créer :** `src/portfolio/allocator.py`, `src/portfolio/risk_overlay.py`,
`src/backtest/multi_strategy_engine.py`, `scripts/backtest_portfolio.py`,
`reports/V2_p5_portfolio_ablation.html`,
`tests/integration/test_portfolio_allocator.py`.

```python
class EqualRiskAllocator:
    """Allocates capital across strategies using vol budgets.
    Each strategy gets weight = target_strat_vol / realized_strat_vol_60d.
    Rescaled so portfolio vol = target_portfolio_vol.
    Capped at max_strategy_weight (default 1/N × 1.5).
    Rebalances weekly."""

    def __init__(self, target_portfolio_vol: float = 0.15,
                 max_strategy_weight: float = 0.5,
                 rebalance_freq_days: int = 7): ...

    def compute_weights(
        self, strategies_pnl_history: dict[str, pl.Series], ts: datetime,
    ) -> dict[str, float]: ...

class MultiStrategyBacktestEngine:
    """Runs N strategies simultaneously with allocator.
    Aggregates positions across strategies.
    Applies global risk overlay (circuit breakers)."""
```

**Critère de gate V2-P5 :**
- Sharpe portfolio > best individual
- MaxDD portfolio < min(MaxDD individuels) × 0.8
- Corrélation realized entre stratégies < 0.5

**Ablation :** retirer chaque stratégie une à une, mesurer impact Sharpe global.

---

### Phase V2-P6 — Paper trading

---

#### TASK-V2-34 [MVP] — WebSocket consumer

**Prérequis :** Gate V2-P5.
**Fichiers à créer :** `src/paper/websocket.py`, `scripts/run_ws_consumer.py`,
`tests/unit/paper/test_websocket.py`.

```python
class BinanceWSConsumer:
    """Subscribe to:
    - kline_1d for spot 5 assets
    - kline_1d for perp 5 assets
    - markPrice + fundingRate for perp 5 assets

    Exponential reconnection (1s → 60s).
    Gap detection > 1 day → alert.
    Persist to data/live/{exchange}_{symbol}_{type}_d1.parquet (append)."""

    async def connect(self) -> None: ...
    async def consume(self) -> AsyncIterator[BarEvent]: ...
```

**Tests :** mock WS, simulate disconnect + reconnect + gap.

---

#### TASK-V2-35 [MVP] — Live inference + executor + reconciliation

**Prérequis :** TASK-V2-34.
**Fichiers à créer :** `src/paper/inference.py`, `src/paper/executor.py`,
`src/paper/reconciliation.py`, `scripts/run_inference.py`,
`scripts/run_paper_executor.py`, `docs/runbook_paper.md`,
`tests/unit/paper/test_inference.py`, `tests/unit/paper/test_executor.py`.

```python
class LiveInferenceService:
    """Loads 3 strategies + allocator + risk overlay.
    On daily bar close: run all 3 strategies, aggregate via allocator,
    apply risk overlay, emit final orders.
    Target latency < 2s."""

class BinanceTestnetExecutor:
    """Spot testnet + USDT-M perp testnet.
    Uses testnet keys from Settings.
    Implements place_order, cancel_order, fetch_positions.
    Retry + idempotency via client_order_id.
    Reconcile local Portfolio with exchange every 30 min."""

def reconcile_daily(
    paper_trades: list[Trade], backtest_result: BacktestResult,
) -> ReconciliationReport:
    """Compare per-strategy: Sharpe paper vs backtest.
    Alert if cumulative Sharpe gap > 30% over 14 days."""
```

**Runbook contenu :** démarrage stack, checks quotidiens, incidents (WS down, API down,
divergence), arrêt contrôlé (flat all + halt).

**Tests intégration :** end-to-end on testnet gated by `TESTNET_ENABLED=1`.

---

### Phase V2-P7 — Monitoring & industrialisation

---

#### TASK-V2-36 [MVP] — Dashboard Streamlit

**Prérequis :** TASK-V2-35 démarré (paper running).
**Fichiers à créer :** `src/monitoring/dashboard.py`.

Pages :
- **Overview** : equity live, PnL 24h/7j/30j, Sharpe glissant, positions par stratégie
- **Strategies** : performance individuelle directional/xs/carry, equity curves
- **Trades** : table filtrable, export CSV
- **Features** : drift score, p-value KS top 20 features
- **System** : uptime WS, latence inférence, divergence backtest/paper

Refresh auto 60s. Données depuis MLflow + parquets live.

---

#### TASK-V2-37 [MVP] — Drift detection + alertes Telegram

**Prérequis :** TASK-V2-36.
**Fichiers à créer :** `src/monitoring/drift.py`, `src/monitoring/alerts.py`,
`tests/unit/monitoring/test_drift.py`, `tests/unit/monitoring/test_alerts.py`.

```python
def detect_feature_drift(
    ref_distribution: pl.DataFrame, current_window: pl.DataFrame,
    features: list[str],
) -> DriftReport:
    """KS-test per feature. Warning if p < 0.01.
    Critical if > 20% features drift simultaneously."""

class TelegramAlerter:
    """python-telegram-bot wrapper. Token from Settings.
    alert_new_trade, alert_drawdown, alert_drift, alert_ws_disconnect.
    Dedup: max 1 alert/hour/type."""
```

Job drift quotidien. Test envoi Telegram.

---

#### TASK-V2-38 [ENRICH] — Réentraînement trimestriel

**Prérequis :** TASK-V2-37.
**Fichiers à créer :** `scripts/retrain_quarterly.py`, `docs/runbook_retrain.md`.

Pipeline :
1. `dvc repro` (fresh dataset)
2. Optuna 50 trials sur fenêtre récente (180 jours)
3. Train ensemble par stratégie
4. Validate WF 3 folds récents
5. Si `Sharpe_test > Sharpe_prod - 15%` → promote MLflow Registry (`Production`)
6. Old model → `Archived`
7. Telegram alert avec résumé

À exécuter au moins 1 fois pour valider le pipeline.

---

## 4. Ordre exact d'implémentation V2

```
─── V1.5 STABLE ───
TASK-V2-01  [MVP] Ingestion 5 actifs
TASK-V2-02  [MVP] Resampling H1 → D1
TASK-V2-03  [MVP] Cost model perp
TASK-V2-04  [MVP] Perp backtest engine
TASK-V2-05  [MVP] Triple barrière cost-aware
TASK-V2-06  [MVP] Baselines D1 + rapport V2_p0
─── Gate V2-P0 ───
TASK-V2-07  [MVP] Ingestion dérivés (5 actifs)
TASK-V2-08  [MVP] Ingestion macro
TASK-V2-09  [MVP] Calendrier
TASK-V2-10  [MVP] Pipeline DVC complet
─── Gate V2-P1 ───
TASK-V2-11  [MVP] Features dérivés
TASK-V2-12  [MVP] Features cross-asset
TASK-V2-13  [MVP] Features régime
TASK-V2-14  [MVP] Features calendrier
TASK-V2-15  [MVP] Feature store V2
TASK-V2-16  [ENRICH] Feature selection
─── Gate V2-P2 ───
TASK-V2-17  [MVP] Strategy base protocol
TASK-V2-18  [MVP] Directional LGBM 3-classes
TASK-V2-19  [MVP] Meta-labeler
TASK-V2-20  [MVP] Strategy directional ML
TASK-V2-21  [ENRICH] LSTM D1 + ensemble
─── Gate V2-P3a ───
TASK-V2-22  [MVP] Universe filter
TASK-V2-23  [MVP] Momentum ranker
TASK-V2-24  [MVP] Strategy cross-sectional
─── Gate V2-P3b ───
TASK-V2-25  [MVP] Funding signal
TASK-V2-26  [MVP] Perp/spot pair manager
TASK-V2-27  [MVP] Strategy funding carry
─── Gate V2-P3c ───
TASK-V2-28  [MVP] Monte Carlo
TASK-V2-29  [MVP] Régime analysis
TASK-V2-30  [MVP] Stress + sensibilité + déterminisme
TASK-V2-31  [MVP] Rapport V2_p4 validation
─── Gate V2-P4 ───
TASK-V2-32  [MVP] Sizing + stops + circuit breakers
TASK-V2-33  [MVP] Portfolio allocator + multi-strategy engine
─── Gate V2-P5 ───
TASK-V2-34  [MVP] WebSocket consumer
TASK-V2-35  [MVP] Inference + executor + reconciliation
─── Gate V2-P6 (12+ semaines running) ───
TASK-V2-36  [MVP] Dashboard Streamlit
TASK-V2-37  [MVP] Drift detection + Telegram
TASK-V2-38  [ENRICH] Réentraînement trimestriel
─── Gate V2-P7 = V2 DONE ───
```

**Total tâches MVP : 33 (vs 43 dans plan V2 initial — coupes assumées).**
**Total tâches ENRICH : 5.**

---

## 5. Commandes de validation V2

```bash
# Phase V2-P0
make dataset-d1                # ingestion + resampling 5 actifs
make labels-d1                 # triple barrière cost-aware
uv run python notebooks/V2_p0_baselines_d1.py

# Phase V2-P1
dvc repro                      # pipeline complet
make audit-v2

# Phase V2-P2
make features-v2
make audit-v2

# Phase V2-P3a/b/c
uv run python scripts/train_directional_ml.py --walk-forward --n-folds 8
uv run python scripts/backtest_cross_sectional.py --walk-forward
uv run python scripts/backtest_funding_carry.py --walk-forward

# Phase V2-P4
uv run python scripts/walk_forward_final_v2.py --n-folds 8
uv run python scripts/stress_costs.py
uv run python scripts/sensitivity_analysis.py
uv run python scripts/determinism_test.py
uv run python scripts/generate_v2_validation_report.py

# Phase V2-P5
uv run python scripts/backtest_portfolio.py --ablation

# Phase V2-P6 (paper trading running)
uv run python scripts/run_ws_consumer.py &
uv run python scripts/run_inference.py &
uv run python scripts/run_paper_executor.py

# Phase V2-P7
streamlit run src/monitoring/dashboard.py
```

---

## 6. Critères de qualité code V2

Tous les critères V1 s'appliquent (lint, type, tests, audit). Ajouts V2 :

- **Tests intégration stratégies :** chaque stratégie a un test walk-forward complet
  sur 6 mois de données mockées (rapide).
- **Tests paper trading :** mock WebSocket + mock executor pour bout-en-bout
  sans dépendance externe.
- **Tests perp engine :** au moins 5 scénarios (long, short, funding, liquidation, basis).
- **Coverage cible :** > 80% sur `src/strategies/`, `src/portfolio/`, `src/risk/`,
  `src/paper/`. Le reste : > 70%.
- **Type hints :** strict sur les nouvelles modules (mypy --strict).

```bash
make lint           # ruff
make type           # mypy strict on src/strategies, src/portfolio, src/paper
make test           # pytest, target > 280 tests passing (V1: 205, V2: +75)
make test-cov       # coverage report
make audit-v2       # leakage audit feature store V2
```

---

## 7. Récapitulatif des coupes vs plan V2 initial

Tâches supprimées du backlog initial (économie ~15 semaines de dev) :

| Tâche initiale | Raison de la coupe |
|---|---|
| TASK-V2-02/03 (on-chain BTC + ETH) | Daily-only, ROI/temps faible, fallbacks fragiles |
| TASK-V2-05 (Fear & Greed) | Daily, retardé, IR faible |
| TASK-V2-08 (Features on-chain) | Conséquence des coupes ingestion |
| TASK-V2-13/14 (Auto-encoder + A/B) | Probabilité go/no-go ~0% sur features V2 |
| TASK-V2-17 (TFT) | ROI insuffisant en D1, LGBM+LSTM suffit |
| TASK-V2-18 (Optuna 200 trials) | 100 trials suffisants en D1 (TASK-V2-30 simplifié) |
| Sentiment features | Pas d'ingestion FGI |
| `src/risk/regime_filter.py` séparé | Régime filter intégré dans `regime_overlay` portfolio |

Tâches ajoutées qui n'étaient pas dans le plan V2 initial :

| Nouvelle tâche | Justification |
|---|---|
| TASK-V2-02 (Resampling H1 → D1) | Migration timeframe = nouveau scope |
| TASK-V2-04 (Perp backtest engine) | Carry strategy nécessite perp |
| TASK-V2-05 (Triple barrière cost-aware) | Labels honnêtes économiquement |
| TASK-V2-06 (Baselines D1) | Validation timeframe avant complexité |
| TASK-V2-22-24 (Cross-sectional complet) | Stratégie 2 entièrement nouvelle |
| TASK-V2-25-27 (Funding carry complet) | Stratégie 3 entièrement nouvelle |
| TASK-V2-33 (Portfolio allocator) | Orchestration multi-stratégie |

**Bilan : -10 tâches lourdes, +12 tâches structurantes. Net : +2 tâches mais
focus économique très supérieur, deadline 4 mois tenable.**
