# code_plan_v2.md

# Plan de code V2 — Extension de la V1

> **Ce document étend le backlog V1.** Il ne modifie aucun module V1 existant
> sauf pour y ajouter des points d'extension. L'architecture V1 reste intacte.
> Chaque tâche V2 suppose que toutes les gates V1 sont passées.

---

## 1. Conventions héritées de V1

Toutes les conventions V1 s'appliquent (stack, style, reproductibilité, 3 règles intangibles).

**Ajouts V2 :**
- **DVC** pour la reproductibilité du pipeline data complet (`dvc.yaml` + `params.yaml`).
- **Optuna** pour le tuning walk-forward (200 trials max).
- **pytorch-forecasting** ajouté pour le TFT.
- **websockets** + **aiohttp** pour le paper trading.
- **python-telegram-bot** pour les alertes.
- **streamlit** pour le dashboard.

---

## 2. Extensions de l'arborescence V1

Nouveaux fichiers et dossiers ajoutés à l'arborescence V1 existante :

```
crypto-dl-trading/
├── configs/
│   ├── datasets/
│   │   ├── feature_store_v1.yaml          # V1 — inchangé
│   │   └── feature_store_v2.yaml          # V2 — toutes familles
│   ├── models/
│   │   ├── lstm_v1.yaml                   # V1 — inchangé
│   │   ├── transformer_v1.yaml            # V1 — inchangé
│   │   ├── tft_v1.yaml                    # V2
│   │   └── ensemble_v2.yaml              # V2
│   ├── tuning/
│   │   └── transformer_search_v1.yaml     # V2
│   └── backtests/
│       ├── default.yaml                   # V1 — inchangé
│       └── stress_costs.yaml              # V2
├── data/
│   ├── raw/
│   │   ├── derivatives/                   # V2
│   │   ├── onchain/                       # V2
│   │   └── macro/                         # V2
│   ├── processed/
│   │   └── feature_store/                 # V1+V2 — même structure
│   └── external/
│       └── calendar.yaml                  # V2
│   └── live/                              # V2 — paper trading data
├── docs/
│   ├── runbook_paper.md                   # V2
│   └── runbook_retrain.md                 # V2
├── reports/
│   ├── audit/                             # V1+V2
│   ├── paper/                             # V2 — reconciliation reports
│   ├── V2_ae_validation.md                # V2
│   ├── V2_dl_vs_baselines.html            # V2
│   ├── V2_full_validation.html            # V2
│   ├── V2_risk_ablation.html              # V2
│   └── V2_stress_costs.md                 # V2
├── scripts/
│   ├── fetch_derivatives.py               # V2
│   ├── fetch_onchain.py                   # V2
│   ├── fetch_macro.py                     # V2
│   ├── train_tft.py                       # V2
│   ├── tune_model.py                      # V2
│   ├── ae_ab_test.py                      # V2
│   ├── train_meta_labeler.py              # V2
│   ├── stress_costs.py                    # V2
│   ├── sensitivity_analysis.py            # V2
│   ├── determinism_test.py                # V2
│   ├── generate_v2_report.py              # V2
│   ├── run_ws_consumer.py                 # V2
│   ├── run_inference.py                   # V2
│   ├── run_paper_executor.py              # V2
│   └── retrain_quarterly.py               # V2
├── src/
│   ├── data/
│   │   └── ingestion/
│   │       ├── ccxt_ohlcv.py              # V1 — inchangé
│   │       ├── derivatives.py             # V2
│   │       ├── onchain_btc.py             # V2
│   │       ├── onchain_eth.py             # V2
│   │       ├── macro.py                   # V2
│   │       └── sentiment_fgi.py           # V2
│   ├── features/
│   │   ├── basic.py                       # V1 — inchangé
│   │   ├── momentum.py                    # V1 — inchangé
│   │   ├── volatility.py                  # V1 — inchangé
│   │   ├── volume.py                      # V1 — inchangé
│   │   ├── derivatives.py                 # V2
│   │   ├── onchain.py                     # V2
│   │   ├── cross_asset.py                 # V2
│   │   ├── regime.py                      # V2
│   │   ├── calendar.py                    # V2
│   │   ├── sentiment.py                   # V2
│   │   ├── pipeline.py                    # V1 — étendu (nouvelles familles via config)
│   │   └── audit.py                       # V1 — inchangé
│   ├── models/
│   │   ├── baselines/                     # V1 — inchangé
│   │   ├── lstm/                          # V1 — inchangé
│   │   ├── transformer/                   # V1 — inchangé
│   │   ├── tft/                           # V2
│   │   │   ├── __init__.py
│   │   │   └── model.py
│   │   ├── denoising_ae/                  # V2
│   │   │   ├── __init__.py
│   │   │   ├── model.py
│   │   │   ├── data.py
│   │   │   └── train.py
│   │   ├── meta_labeling/                 # V2
│   │   │   ├── __init__.py
│   │   │   ├── meta.py
│   │   │   └── train.py
│   │   └── ensemble.py                    # V1 étendu → hétérogène V2
│   ├── training/
│   │   ├── datasets.py                    # V1 — inchangé
│   │   ├── losses.py                      # V2
│   │   └── tuning.py                      # V2
│   ├── backtest/                          # V1 — inchangé
│   ├── validation/
│   │   ├── splits.py                      # V1 — inchangé
│   │   ├── walk_forward.py                # V1 — inchangé
│   │   ├── monte_carlo.py                 # V2
│   │   └── regime_analysis.py             # V2
│   ├── risk/                              # V2 — nouveau module complet
│   │   ├── __init__.py
│   │   ├── sizing.py
│   │   ├── stops.py
│   │   ├── regime_filter.py
│   │   ├── circuit_breakers.py
│   │   └── risk_manager.py
│   ├── paper/                             # V2 — nouveau module complet
│   │   ├── __init__.py
│   │   ├── websocket.py
│   │   ├── inference.py
│   │   ├── executor.py
│   │   └── reconciliation.py
│   ├── monitoring/                        # V2 — nouveau module complet
│   │   ├── __init__.py
│   │   ├── dashboard.py
│   │   ├── drift.py
│   │   └── alerts.py
│   └── tracking/
│       └── mlflow_utils.py                # V1 — inchangé
├── dvc.yaml                               # V2
├── params.yaml                            # V2
└── ...                                    # V1 files inchangés
```

---

## 3. Backlog V2 — tâche par tâche

### Phase V2-P1 — Données enrichies

---

#### TASK-V2-01 — Ingestion dérivés Binance (funding, OI, long/short)

**Prérequis :** V1 gate V1-P4 passée.
**Fichiers à créer :** `src/data/ingestion/derivatives.py`, `scripts/fetch_derivatives.py`, `tests/unit/data/ingestion/test_derivatives.py`.

**Classes/fonctions clés :**

```python
class BinanceDerivativesFetcher:
    """Public endpoints, no API key required."""
    
    async def fetch_funding_rate(
        self, symbol: str, since: datetime, until: datetime,
    ) -> pl.DataFrame:
        """Returns (ts, funding_rate, mark_price). Endpoint: fapi/v1/fundingRate."""

    async def fetch_open_interest_hist(
        self, symbol: str, period: str = "1h", since: datetime = ..., until: datetime = ...,
    ) -> pl.DataFrame:
        """Returns (ts, open_interest, open_interest_value_usd)."""

    async def fetch_long_short_ratio(
        self, symbol: str, period: str = "1h", since: datetime = ..., until: datetime = ...,
    ) -> pl.DataFrame:
        """Returns (ts, long_short_ratio, long_account, short_account)."""

async def fetch_all_derivatives(
    symbol: str, since: datetime, until: datetime,
) -> dict[str, pl.DataFrame]:
    """Orchestrate all 3 fetches in parallel via httpx.AsyncClient."""
```

httpx.AsyncClient, rate limit 20 req/s. Sauvegarde dans `PATHS.DATA_RAW / "derivatives"`.

**Tests attendus :** respx mock httpx, pagination, retry, alignement temporel.
**Lien V1 :** utilise `src/data/exceptions.py`, `src/config/` de V1.

---

#### TASK-V2-02 — Ingestion on-chain BTC

**Prérequis :** TASK-V2-01.
**Fichiers à créer :** `src/data/ingestion/onchain_btc.py`, `tests/unit/data/ingestion/test_onchain_btc.py`.

```python
class OnchainBTCProvider(Protocol):
    def fetch_exchange_netflow(self, since, until) -> pl.DataFrame: ...
    def fetch_active_addresses(self, since, until) -> pl.DataFrame: ...
    def fetch_nupl(self, since, until) -> pl.DataFrame: ...
    def fetch_mvrv(self, since, until) -> pl.DataFrame: ...
    def fetch_sopr(self, since, until) -> pl.DataFrame: ...

class GlassnodeProvider:
    """Requires Settings().glassnode_api_key. Raises OnchainProviderUnavailable if absent."""

class PublicFallbackProvider:
    """Free public data sources as fallback."""

class OnchainBTCFetcher:
    """Tries providers in configured order. Applies daily→H1 ffill with _ffill_age_hours."""
```

Granularité : on-chain est daily → forward-fill vers H1 UTC, max 48h.
Sauvegarde dans `PATHS.DATA_RAW / "onchain" / f"btc_{metric}.parquet"`.

**Tests attendus :** mock HTTP, fallback, ffill avec âge, max_hours respecté.

---

#### TASK-V2-03 — Ingestion on-chain ETH

**Prérequis :** TASK-V2-02.
**Fichiers à créer :** `src/data/ingestion/onchain_eth.py`, `tests/unit/data/ingestion/test_onchain_eth.py`.

```python
class EtherscanGasFetcher:
    """fetch_gas_history → (ts H1, gas_gwei_mean, gas_gwei_median)"""

class DefiLlamaTVLFetcher:
    """fetch_eth_tvl → (ts daily, tvl_usd)"""

class BeaconChainFetcher:
    """fetch_staking_stats → (ts daily, validators_active, eth_staked, apr_pct)"""

class EthBurnFetcher:
    """fetch_burn_issuance → (ts daily, eth_burned, eth_issued, net_issuance)"""

class OnchainETHFetcher:
    """Orchestrate + ffill H1 with _ffill_age_hours."""
```

**Tests attendus :** mockés, ffill max 48h.

---

#### TASK-V2-04 — Ingestion macro et calendrier

**Prérequis :** TASK-V2-03.
**Fichiers à créer :** `src/data/ingestion/macro.py`, `data/external/calendar.yaml`, `tests/unit/data/ingestion/test_macro.py`.

```python
class YahooFinanceFetcher:
    """fetch_series(ticker, since, until) → (ts daily, close). Tickers: DX-Y.NYB, ^TNX, ^VIX, ^GSPC, ^IXIC."""

def load_calendar_events() -> CalendarEvents:
    """Load FOMC dates, BTC halvings, ETH upgrades from YAML."""
```

Marchés fermés weekend → ffill H1 avec `_ffill_age_hours`, max 80h.

```yaml
# data/external/calendar.yaml
fomc_dates: [2024-01-31, 2024-03-20, ...]
btc_halvings: [2012-11-28, 2016-07-09, 2020-05-11, 2024-04-20]
eth_major_upgrades:
  - {name: Merge, date: 2022-09-15}
  - {name: Shanghai, date: 2023-04-12}
  - {name: Dencun, date: 2024-03-13}
```

---

#### TASK-V2-05 — Ingestion sentiment Fear & Greed

**Prérequis :** TASK-V2-04.
**Fichiers à créer :** `src/data/ingestion/sentiment_fgi.py`, `tests/unit/data/ingestion/test_sentiment.py`.

```python
class FearGreedFetcher:
    """Scrape alternative.me/crypto/fear-and-greed-index/ → (ts daily, fgi_value 0-100)."""
    async def fetch(self, since: datetime, until: datetime) -> pl.DataFrame: ...
```

Granularité daily → ffill H1. Cache local 24h.

---

#### TASK-V2-06 — Pipeline DVC reproductible

**Prérequis :** TASK-V2-05.
**Fichiers à créer :** `dvc.yaml`, `params.yaml`, scripts CLI minces par stage.

```yaml
# dvc.yaml
stages:
  fetch_ohlcv:
    cmd: uv run python scripts/fetch_ohlcv.py --config params.yaml
    deps: [src/data/ingestion/ccxt_ohlcv.py]
    outs: [data/raw/ohlcv/]
  
  fetch_derivatives:
    cmd: uv run python scripts/fetch_derivatives.py
    deps: [src/data/ingestion/derivatives.py]
    outs: [data/raw/derivatives/]
  
  fetch_onchain:
    cmd: uv run python scripts/fetch_onchain.py
    deps: [src/data/ingestion/onchain_btc.py, src/data/ingestion/onchain_eth.py]
    outs: [data/raw/onchain/]
  
  fetch_macro:
    cmd: uv run python scripts/fetch_macro.py
    deps: [src/data/ingestion/macro.py]
    outs: [data/raw/macro/]
  
  clean_align:
    cmd: uv run python scripts/clean_align.py
    deps: [data/raw/, src/data/cleaning/]
    outs: [data/processed/ohlcv/]
  
  generate_labels:
    cmd: uv run python scripts/generate_labels.py
    deps: [data/processed/ohlcv/, src/labels/]
    outs: [data/processed/labels/]
  
  build_features:
    cmd: uv run python scripts/build_features.py
    deps: [data/processed/, src/features/, configs/datasets/feature_store_v2.yaml]
    outs: [data/processed/feature_store/]
  
  audit:
    cmd: uv run python -m src.features.audit
    deps: [data/processed/feature_store/]
```

```yaml
# params.yaml
fetch:
  symbols: [BTC/USDT, ETH/USDT]
  timeframes: [1h]
  start_date: '2021-01-01'
  exchanges: [binance]
clean:
  max_ffill_hours_macro: 80
  max_ffill_hours_onchain: 48
  max_ffill_hours_derivatives: 8
labels:
  horizons_bars: [24, 72]
  triple_barrier_tp_mult: 2.0
  triple_barrier_sl_mult: 1.0
  volatility_window: 24
```

Cible Makefile : `make dataset-v2` → `dvc repro` + `make audit`.

**Tests attendus :** `tests/integration/test_dvc_pipeline.py` — `dvc repro` sur config mini (1 mois, 1 symbole).

---

### Phase V2-P2 — Features avancées + auto-encodeur

---

#### TASK-V2-07 — Features dérivés

**Prérequis :** TASK-V2-06.
**Fichiers à créer :** `src/features/derivatives.py`, `tests/unit/features/test_derivatives.py`.

```python
def compute_derivatives_features(df_ohlcv: pl.DataFrame, df_deriv: pl.DataFrame) -> pl.DataFrame:
    """funding_rate_zscore_7d, funding_rate_zscore_30d, funding_rate_cumulative_7d,
    funding_regime (1 if > Q80 30d, -1 if < Q20, 0),
    open_interest_pct_change_24h, open_interest_pct_change_7d, oi_zscore_30d,
    long_short_ratio_zscore_14d,
    crowding_flag (1 if lsr > 2.5, -1 if < 0.6, 0),
    deriv_data_age_hours (mean of ffill ages)."""
```

**Tests :** causalité, quantiles causaux, crowding_flag bounds.
**Lien V1 :** s'intègre au `FeatureStoreBuilder` via config YAML famille `derivatives`.

---

#### TASK-V2-08 — Features on-chain

**Prérequis :** TASK-V2-07.
**Fichiers à créer :** `src/features/onchain.py`, `tests/unit/features/test_onchain.py`.

```python
def compute_onchain_features(
    df_ohlcv: pl.DataFrame, df_onchain: pl.DataFrame, symbol: Symbol,
) -> pl.DataFrame:
    """For each metric: raw value, zscore_30d, pct_change_7d.
    BTC: nupl, mvrv, sopr, active_addresses, exchange_netflow + mvrv/mvrv_mean_180d.
    ETH: gas, tvl, staking, burn + eth_gas_vs_price_zscore_30d, eth_staking_apr_zscore.
    Cross: btc_miner_reserves_pct_change_30d.
    onchain_data_staleness_hours (max ffill ages at t)."""
```

**Tests :** causalité, staleness tracking, cohérence cross BTC/ETH.

---

#### TASK-V2-09 — Features cross-asset

**Prérequis :** TASK-V2-08.
**Fichiers à créer :** `src/features/cross_asset.py`, `tests/unit/features/test_cross_asset.py`.

```python
def compute_cross_asset_features(
    df_btc: pl.DataFrame, df_eth: pl.DataFrame, df_macro: pl.DataFrame,
) -> pl.DataFrame:
    """eth_btc_ratio, eth_btc_ratio_zscore_30d,
    eth_btc_correlation_rolling_30d (on log returns),
    eth_btc_beta_30d,
    btc_vs_dxy_corr_30d, btc_vs_ndx_corr_30d, btc_vs_vix_corr_30d."""
```

---

#### TASK-V2-10 — Features régime

**Prérequis :** TASK-V2-09.
**Fichiers à créer :** `src/features/regime.py`, `tests/unit/features/test_regime.py`.

```python
def compute_regime_features(df_ohlcv: pl.DataFrame) -> pl.DataFrame:
    """adx_14, trend_strength (adx normalized 0-1),
    bull_bear_ma_regime (1 if close > MA_200d, -1 else),
    volatility_regime (1 low, 2 medium, 3 high — quantiles rolling 180d),
    hurst_exponent_30d,
    regime_label: deterministic rules → {trend_up, trend_down, range, high_vol_shock}."""
```

**Tests :** causalité, ADX vs reference, regime_label consistency.

---

#### TASK-V2-11 — Features calendrier

**Prérequis :** TASK-V2-10.
**Fichiers à créer :** `src/features/calendar.py`, `tests/unit/features/test_calendar.py`.

```python
def compute_calendar_features(df: pl.DataFrame) -> pl.DataFrame:
    """hour_of_day_sin, hour_of_day_cos, day_of_week_sin, day_of_week_cos,
    is_weekend, is_us_holiday,
    hours_to_next_fomc, hours_since_last_fomc,
    days_to_next_btc_halving, days_since_last_halving,
    is_month_end, is_quarter_end, is_year_end."""
```

---

#### TASK-V2-12 — Features sentiment

**Prérequis :** TASK-V2-11.
**Fichiers à créer :** `src/features/sentiment.py`, `tests/unit/features/test_sentiment.py`.

```python
def compute_sentiment_features(df: pl.DataFrame, df_fgi: pl.DataFrame) -> pl.DataFrame:
    """fear_greed_index, fear_greed_zscore_30d,
    fear_greed_regime: extreme_fear (<20), fear (20-40), neutral (40-60),
    greed (60-80), extreme_greed (>80)."""
```

---

#### TASK-V2-13 — Auto-encodeur de denoising

**Prérequis :** TASK-V2-12.
**Fichiers à créer :** `src/models/denoising_ae/model.py`, `src/models/denoising_ae/data.py`, `src/models/denoising_ae/train.py`, `scripts/train_denoising_ae.py`, `tests/unit/models/test_denoising_ae.py`.

```python
# model.py
class DenoisingAE(LightningModule):
    """Encoder: 3 linear layers (256→128→latent_dim). Decoder: symmetric.
    Noise: gaussian σ or masking p=0.15 (configurable).
    Loss: MSE reconstruction + optional L1 on latent.
    Activation: GELU. Dropout 0.1 on encoder."""

# data.py — sliding windows (64 bars) of features, min-max normalization fit on train

# train.py — CLI, split chronological, Lightning + EarlyStopping + ModelCheckpoint + MLflow
```

**Tests :** forward shape, loss decreases 1 epoch, determinism seed.

---

#### TASK-V2-14 — Validation A/B de l'auto-encodeur

**Prérequis :** TASK-V2-13.
**Fichiers à créer :** `scripts/ae_ab_test.py`, `reports/V2_ae_validation.md`.

**Protocole strict :**
1. Infer AE embedding (latent 8-16 dims) sans bruit sur toute la période.
2. Feature store A = sans AE. Feature store B = A + `ae_z0..ae_zN`.
3. LGBM baseline sur A et B, même walk-forward 5 folds, mêmes hparams.
4. Comparer par régime : AUC, Sharpe backtest.
5. **Décision :**
   - Gain AUC ≥ +1pt ET Sharpe ↑ sur ≥ 2/4 régimes → adopter AE.
   - Sinon → rejeter. Documenter. Retirer du pipeline. Garder le code.
6. Documenter dans `reports/V2_ae_validation.md` + `CHANGELOG.md`.

---

#### TASK-V2-15 — Mise à jour feature store V2

**Prérequis :** TASK-V2-14.
**Fichiers à modifier :** `src/features/pipeline.py` (extension), `configs/datasets/feature_store_v2.yaml`.

Étendre `FeatureStoreBuilder` pour charger les nouvelles familles via config :
```yaml
# feature_store_v2.yaml
families:
  - momentum
  - volatility
  - volume
  - derivatives
  - onchain
  - cross_asset
  - regime
  - calendar
  - sentiment
  - ae_embedding  # only if adopted in TASK-V2-14
```

L'audit post-build reste obligatoire.

---

### Phase V2-P3 — Modèles avancés

---

#### TASK-V2-16 — Losses orientées décision

**Prérequis :** Gate V2-P2.
**Fichiers à créer :** `src/training/losses.py`, `tests/unit/training/test_losses.py`.

```python
class FocalLoss(nn.Module):
    """alpha: class weights, gamma: focusing parameter. Reproduces CE if gamma=0."""

class MagnitudeWeightedCrossEntropy(nn.Module):
    """Weight each sample by max(|fwd_return|, min_weight * median). Floor prevents
    crushing neutral class."""
```

**Tests :** FocalLoss(gamma=0) == CE, MagnitudeWeighted larger on big returns, no NaN on extreme inputs.

---

#### TASK-V2-17 — TFT (Temporal Fusion Transformer)

**Prérequis :** TASK-V2-16.
**Fichiers à créer :** `src/models/tft/model.py`, `scripts/train_tft.py`, `configs/models/tft_v1.yaml`, `notebooks/V2_tft_interpretability.ipynb`, `tests/unit/models/test_tft.py`.

```python
def build_tft_datasets(
    df: pl.DataFrame,
    feature_cols_static: list[str],       # symbol (categorical)
    feature_cols_known: list[str],         # calendar features
    feature_cols_observed: list[str],      # all other features
    target_col: str,
    max_encoder_length: int = 168,
    max_prediction_length: int = 24,
    train_split: TemporalSplit = ...,
    val_split: TemporalSplit = ...,
) -> TimeSeriesDataSet: ...

def build_tft_model(
    dataset: TimeSeriesDataSet,
    hidden_size: int = 64,
    attention_head_size: int = 4,
    dropout: float = 0.1,
) -> TemporalFusionTransformer: ...
```

Contrainte laptop : `max_encoder_length=168` (réduire à 96 si OOM), `batch=32`.
Notebook interprétabilité : attention weights + variable importances TFT.

**Tests :** `test_build_datasets_temporal_order`, `test_model_forward`.

---

#### TASK-V2-18 — Tuning Optuna walk-forward

**Prérequis :** TASK-V2-17.
**Fichiers à créer :** `src/training/tuning.py`, `configs/tuning/transformer_search_v1.yaml`, `scripts/tune_model.py`, `tests/unit/training/test_tuning.py`.

```python
def tune_model(
    model_class: type,
    search_space: dict,
    n_trials: int = 200,
    folds: list[TemporalSplit] = ...,
    metric: str = "val_auc",
    direction: str = "maximize",
) -> optuna.Study:
    """Each trial: sample hparams, for each fold → fit, eval val.
    Objective = mean metric across folds. MedianPruner. TPESampler(seed=42).
    MLflow: parent run + child run per trial."""
```

Config YAML espace de recherche :
```yaml
lr: {type: loguniform, low: 1e-5, high: 1e-2}
d_model: {type: categorical, choices: [64, 128, 256]}
n_heads: {type: categorical, choices: [2, 4, 8]}
n_layers: {type: int, low: 2, high: 6}
dropout: {type: uniform, low: 0.0, high: 0.3}
batch_size: {type: categorical, choices: [32, 64, 128]}
```

Budget max : 200 trials. Si > 3 jours local → RunPod.

**Tests :** `test_tuning_runs_n_trials`, `test_pruning_works`.

---

#### TASK-V2-19 — Ensemble hétérogène V2

**Prérequis :** TASK-V2-18.
**Fichiers à modifier :** `src/models/ensemble.py` (extension).

```python
class EnsembleClassifier:
    # V1: homogeneous multi-seed
    # V2 extension: heterogeneous (LGBM + LSTM + Transformer + TFT)
    def __init__(self, models: list, aggregation: Literal["mean", "median", "vote"] = "mean",
                 weights: list[float] | None = None): ...
```

Seeds V2 : `[42, 1337, 7, 2024, 31415]` (5 seeds per model type).

---

#### TASK-V2-20 — Meta-labeling

**Prérequis :** TASK-V2-19.
**Fichiers à créer :** `src/models/meta_labeling/meta.py`, `src/models/meta_labeling/train.py`, `scripts/train_meta_labeler.py`, `tests/unit/models/test_meta_labeling.py`.

```python
def generate_meta_labels(
    primary_signals: pl.Series,
    realized_returns: pl.Series,
    transaction_cost_bps: float,
) -> pl.Series:
    """For each non-neutral primary signal: meta_label=1 if trade profitable net of costs, 0 else."""

class MetaLabeler:
    """LightGBM classifier on meta features = primary features + primary proba + context (regime, vol)."""
    def fit(self, X_meta: pl.DataFrame, y_meta: pl.Series) -> None: ...
    def predict_filter(self, primary_signal: pl.Series, X_meta: pl.DataFrame) -> pl.Series: ...
    def save(self, path: Path) -> None: ...
    def load(self, path: Path) -> None: ...
```

**Tests :** `test_meta_labels_match_manual`, `test_meta_filter_reduces_trades`.
**Attendu :** -30% trades, +40% précision.

---

#### TASK-V2-21 — Benchmark V2 complet

**Prérequis :** TASK-V2-20.
**Fichiers à créer :** `scripts/generate_v2_report.py`, `reports/V2_dl_vs_baselines.html`.

Rapport incluant : BH BTC, BH ETH, Donchian, MACross, RSI, LGBM V1, LGBM V2, LSTM, Transformer, TFT, Ensemble V2, Primary+Meta.

Sections : tableau métriques × actif, equity curves par fold WF, performance par régime, matrice corrélation stratégies, analyse overfit (train vs test AUC).

---

### Phase V2-P4 — Validation robuste

---

#### TASK-V2-22 — Walk-forward 8+ folds

**Prérequis :** Gate V2-P3.
Utilise `src/validation/walk_forward.py` existant avec `n_folds=8`. Run expanding + rolling.

---

#### TASK-V2-23 — Monte Carlo sur trades

**Fichiers à créer :** `src/validation/monte_carlo.py`, `tests/unit/validation/test_monte_carlo.py`.

```python
def bootstrap_trade_sequence(
    trades: list[Trade], n_simulations: int = 10000, seed: int = 42,
) -> list[pl.DataFrame]:
    """Resample trades with replacement, rebuild equity curves."""

def block_bootstrap_returns(
    returns: np.ndarray, block_size: int = 24, n_simulations: int = 10000,
) -> np.ndarray:
    """Preserve local autocorrelation."""

@dataclass
class BootstrapReport:
    sharpe_distribution: np.ndarray
    maxdd_distribution: np.ndarray
    quantiles: dict[str, float]  # 5, 25, 50, 75, 95
    prob_sharpe_gt_0: float
    prob_sharpe_gt_1: float
```

**Gate criterion :** 5th percentile Sharpe > 0.

---

#### TASK-V2-24 — Analyse par régime

**Fichiers à créer :** `src/validation/regime_analysis.py`.

```python
REGIME_DEFS = {
    "bull_2020_2021": ("2020-10-01", "2021-11-30"),
    "bear_2022": ("2022-01-01", "2022-12-31"),
    "range_2023": ("2023-01-01", "2023-10-31"),
    "recovery_2024": ("2023-11-01", "latest"),
}

def evaluate_by_regime(
    result: BacktestResult, regime_defs: dict,
) -> dict[str, PerformanceReport]: ...
```

**Criterion :** Sharpe > 0 in ≥ 3/4 regimes.

---

#### TASK-V2-25 — Stress tests coûts

**Fichiers à créer :** `scripts/stress_costs.py`, `reports/V2_stress_costs.md`.

Configs : baseline, frais × 1.5, frais × 2, slippage × 2, combo frais × 1.5 + slippage × 1.5, funding × 2.
Tableau : config → Sharpe net, MaxDD, n_trades.

**Criterion :** Sharpe > 0 on most severe combo.

---

#### TASK-V2-26 — Sensibilité hparams

**Fichiers à créer :** `scripts/sensitivity_analysis.py`, `reports/V2_sensitivity.md`.

Pour chaque hparam clé (lr, dropout, n_layers, d_model, window_size) : évaluer à -10%, -5%, baseline, +5%, +10%. Flag rouge si variation 10% → Sharpe chute > 30%.

---

#### TASK-V2-27 — Déterminisme multi-seeds

**Fichiers à créer :** `scripts/determinism_test.py`, `reports/V2_determinism.md`.

10 seeds : `[42, 1, 7, 1337, 2024, 3, 100, 500, 1000, 9999]`.
Stats : median, IQR, std Sharpe/MaxDD/PF. Flag rouge si std/median > 0.3.

---

#### TASK-V2-28 — Rapport V2 validation consolidé

**Fichiers à créer :** `scripts/generate_v2_validation_report.py`, `reports/V2_full_validation.html`.

HTML avec : résumé go/no-go, WF expanding + rolling, Monte Carlo, régimes, stress coûts, sensibilité, déterminisme.

---

### Phase V2-P5 — Risk management

---

#### TASK-V2-29 — Sizing par volatilité cible

**Fichiers à créer :** `src/risk/sizing.py`, `tests/unit/risk/test_sizing.py`.

```python
def vol_target_position_size(
    equity: float, target_vol_annual: float, realized_vol_annual: float,
    max_risk_per_trade_pct: float = 1.5, max_leverage: float = 2.0,
) -> float:
    """notional = equity * (target_vol / realized_vol), capped by risk and leverage."""

def confidence_modulation(
    prob: float, neutral_band: tuple[float, float] = (0.45, 0.55),
    max_scale: float = 1.0,
) -> float:
    """Bounded [0, max_scale]. Returns 0 in neutral band, sigmoid-like outside."""

def kelly_capped(edge: float, odds: float, cap: float = 0.25) -> float:
    """Reference only. Capped Kelly fraction."""
```

Rapport A/B : sizing fixe vs sizing vol sur walk-forward OOS.

---

#### TASK-V2-30 — Stops

**Fichiers à créer :** `src/risk/stops.py`, `tests/unit/risk/test_stops.py`.

```python
def atr_stop_loss(entry_price: float, atr: float, mult: float = 2.5,
                   side: OrderSide = ...) -> float: ...

def trailing_stop(entry_price: float, current_price: float, atr: float,
                   mult: float = 2.0, high_watermark: float = ...,
                   activation_r: float = 1.0, side: OrderSide = ...) -> float: ...

def time_stop(entry_ts: datetime, current_ts: datetime, max_bars: int) -> bool: ...
```

Intégration via wrapper Strategy.

---

#### TASK-V2-31 — Filtre de régime

**Fichiers à créer :** `src/risk/regime_filter.py`, `tests/unit/risk/test_regime_filter.py`.

```python
class RegimeFilter:
    """Multiplicator [0, 1] on position size based on detected regime.
    Configurable to cut entirely in high_vol_shock."""
    def __init__(self, min_trend_strength: float = ..., max_vol_regime: int = ...,
                 required_labels: set[str] = ...): ...
    def scale(self, regime_label: str, vol_regime: int, trend_strength: float) -> float: ...
```

---

#### TASK-V2-32 — Circuit breakers

**Fichiers à créer :** `src/risk/circuit_breakers.py`, `tests/unit/risk/test_circuit_breakers.py`.

```python
class CircuitBreakers:
    """Daily DD > 3% → no new entries 24h.
    Weekly DD > 8% → halt 1 week.
    Equity DD from peak > 20% → total halt, manual reset."""
    def check(self, portfolio: Portfolio, ts: datetime) -> HaltDecision: ...
```

Test sur crashs historiques : mars 2020, mai 2021, FTX nov 2022.

---

#### TASK-V2-33 — Orchestrateur risk manager

**Fichiers à créer :** `src/risk/risk_manager.py`, `reports/V2_risk_ablation.html`.

```python
class RiskManager:
    """Assembles sizing + stops + regime_filter + circuit_breakers."""
    def __init__(self, sizing, stops, regime_filter, breakers): ...
    def process_signal(self, signal, features, portfolio, ts) -> list[Order]: ...

class RiskManagedStrategy:
    """Wraps base Strategy with RiskManager post-processing."""
    def __init__(self, base: Strategy, risk_manager: RiskManager): ...
```

Rapport ablation : performance avec/sans chaque composant.

---

### Phase V2-P6 — Paper trading

---

#### TASK-V2-34 — WebSocket temps réel

**Fichiers à créer :** `src/paper/websocket.py`, `scripts/run_ws_consumer.py`, `tests/unit/paper/test_websocket.py`.

```python
class BinanceWSConsumer:
    """Subscribe BTC/USDT + ETH/USDT: kline_1h, markPrice, fundingRate.
    Exponential reconnection. Gap detection > 2h → alert.
    Persist to data/live/{exchange}_{symbol}_h1.parquet (append)."""
    async def connect(self) -> None: ...
    async def consume(self) -> AsyncIterator[BarEvent]: ...
```

**Tests :** mock WS, simulate disconnect + reconnect + gap.

---

#### TASK-V2-35 — Moteur d'inférence live

**Fichiers à créer :** `src/paper/inference.py`, `scripts/run_inference.py`, `tests/unit/paper/test_inference.py`.

```python
class LiveInferenceService:
    """Load ensemble + scaler + meta-labeler + risk manager from MLflow Registry.
    On 'bar closed' trigger: recompute features on last 168 hours,
    apply scaler, predict, apply meta + risk, emit decision.
    Target latency < 2s."""
    def __init__(self, model_name: str = "crypto_dl_ensemble", stage: str = "Production"): ...
    async def on_bar_closed(self, bar: BarEvent) -> TradeDecision: ...
```

**Tests :** end-to-end on synthetic bar, latency assertion, determinism.

---

#### TASK-V2-36 — Exécuteur paper Binance testnet

**Fichiers à créer :** `src/paper/executor.py`, `scripts/run_paper_executor.py`, `tests/unit/paper/test_executor.py`.

```python
class BinanceTestnetExecutor:
    """Uses testnet keys from Settings. Implements place_order, cancel_order,
    fetch_positions, fetch_orders async. Retry + idempotency via client_order_id.
    Reconcile local Portfolio with exchange every 5 min → flag desync."""
```

**Tests :** httpx_mock + integration test gated by `TESTNET_ENABLED=1`.

---

#### TASK-V2-37 — Réconciliation quotidienne

**Fichiers à créer :** `src/paper/reconciliation.py`, `tests/unit/paper/test_reconciliation.py`.

```python
def reconcile_daily(paper_trades: list, backtest_result: BacktestResult) -> ReconciliationReport:
    """Compare trade-by-trade: entry_price, fill_time, slippage deltas.
    Alert if cumulative Sharpe gap > 20% over 14 days."""
```

Cron job quotidien. Résultats dans `reports/paper/reconciliation_{date}.md`.
Logge MLflow experiment `paper_trading`.

---

#### TASK-V2-38 — Runbook opérationnel

**Fichiers à créer :** `docs/runbook_paper.md`.

Couvre : démarrage stack, checks quotidiens, procédure incident (WS down, API down, divergence), arrêt contrôlé (flat all + halt), réentraînement si drift.

---

### Phase V2-P7 — Monitoring & industrialisation

---

#### TASK-V2-39 — Dashboard Streamlit

**Fichiers à créer :** `src/monitoring/dashboard.py`.

Pages : Overview (equity live, PnL 24h/7j/30j, positions, Sharpe glissant), Trades (table + filtres), Features (drift score, p-value KS), Signals (historique, probas), System (uptime WS, latence, desync).
Refresh auto 30s. Données depuis MLflow + parquets live.

---

#### TASK-V2-40 — Drift detection

**Fichiers à créer :** `src/monitoring/drift.py`, `tests/unit/monitoring/test_drift.py`.

```python
def detect_feature_drift(
    ref_distribution: pl.DataFrame,  # from training data
    current_window: pl.DataFrame,    # last 7 days
    features: list[str],
) -> DriftReport:
    """KS-test per feature. Warning if p < 0.01. Critical if > 20% features drift."""
```

Job horaire. Complément PSI sur catégorielles. Alerte Telegram si critique.

---

#### TASK-V2-41 — Alertes Telegram

**Fichiers à créer :** `src/monitoring/alerts.py`, `tests/unit/monitoring/test_alerts.py`.

```python
class TelegramAlerter:
    """Wrapper python-telegram-bot. Token from Settings.
    Functions: alert_new_trade, alert_drawdown, alert_drift, alert_ws_disconnect.
    Dedup: max 1 alert/hour/type."""
```

---

#### TASK-V2-42 — Réentraînement trimestriel

**Fichiers à créer :** `scripts/retrain_quarterly.py`, `docs/runbook_retrain.md`.

Pipeline :
1. `dvc repro` (fresh dataset)
2. Optuna 50 trials on recent window
3. Train ensemble multi-seed
4. Validate WF 3 recent folds
5. If `Sharpe_test > Sharpe_prod - 15%` → promote MLflow Registry (`Production`)
6. Old model → `Archived`
7. Telegram alert with summary

---

#### TASK-V2-43 — MLflow Registry + rollback

MLflow model registry : `crypto_dl_ensemble_v{n}`. Stages : None / Staging / Production / Archived.
`LiveInferenceService` loads from Registry stage `Production`.
Makefile : `make rollback MODEL_VERSION=42`.

---

## 4. Ordre exact d'implémentation V2

```
─── V1 DONE (toutes gates passées) ───
TASK-V2-01  Ingestion dérivés
TASK-V2-02  Ingestion on-chain BTC
TASK-V2-03  Ingestion on-chain ETH
TASK-V2-04  Ingestion macro + calendrier
TASK-V2-05  Ingestion sentiment FGI
TASK-V2-06  Pipeline DVC
─── Gate V2-P1 ───
TASK-V2-07  Features dérivés
TASK-V2-08  Features on-chain
TASK-V2-09  Features cross-asset
TASK-V2-10  Features régime
TASK-V2-11  Features calendrier
TASK-V2-12  Features sentiment
TASK-V2-13  Auto-encodeur denoising
TASK-V2-14  Validation A/B auto-encodeur
TASK-V2-15  Feature store V2
─── Gate V2-P2 ───
TASK-V2-16  Losses orientées décision
TASK-V2-17  TFT
TASK-V2-18  Tuning Optuna
TASK-V2-19  Ensemble hétérogène V2
TASK-V2-20  Meta-labeling
TASK-V2-21  Benchmark V2
─── Gate V2-P3 ───
TASK-V2-22  Walk-forward 8+ folds
TASK-V2-23  Monte Carlo
TASK-V2-24  Analyse par régime
TASK-V2-25  Stress tests coûts
TASK-V2-26  Sensibilité hparams
TASK-V2-27  Déterminisme multi-seeds
TASK-V2-28  Rapport validation consolidé
─── Gate V2-P4 ───
TASK-V2-29  Sizing vol
TASK-V2-30  Stops
TASK-V2-31  Filtre régime
TASK-V2-32  Circuit breakers
TASK-V2-33  Risk manager orchestrateur
─── Gate V2-P5 ───
TASK-V2-34  WebSocket temps réel
TASK-V2-35  Inférence live
TASK-V2-36  Exécuteur paper testnet
TASK-V2-37  Réconciliation quotidienne
TASK-V2-38  Runbook paper
─── Gate V2-P6 (8+ semaines running) ───
TASK-V2-39  Dashboard Streamlit
TASK-V2-40  Drift detection
TASK-V2-41  Alertes Telegram
TASK-V2-42  Réentraînement trimestriel
TASK-V2-43  MLflow Registry + rollback
─── Gate V2-P7 = V2 DONE ───
```

---

## 5. Commandes de validation V2

```bash
# Data pipeline
dvc repro
make audit

# Full validation
uv run python scripts/walk_forward_final.py --n-folds 8
uv run python scripts/stress_costs.py
uv run python scripts/sensitivity_analysis.py
uv run python scripts/determinism_test.py
uv run python scripts/generate_v2_validation_report.py

# Paper trading
uv run python scripts/run_ws_consumer.py &
uv run python scripts/run_inference.py &
uv run python scripts/run_paper_executor.py

# Monitoring
streamlit run src/monitoring/dashboard.py
make rollback MODEL_VERSION=42
```
