# code_plan_v1.md

# Plan de code V1 — Backlog codable tâche par tâche

> **Ce document est le contrat d'implémentation de la V1.**
> Chaque tâche se termine par du code + des tests + une ligne dans `CHANGELOG.md`.
> Aucune tâche ne démarre avant que les critères d'acceptation de la précédente soient validés.

---

## 1. Conventions globales

Ces règles s'appliquent à **chaque fichier, chaque fonction, chaque commit**.

### Stack

- **Python 3.11** exclusivement.
- **uv** pour l'environnement et les dépendances. `pyproject.toml` + `uv.lock` versionnés.
- **ruff** pour lint et format (line-length 100).
- **mypy** avec `disallow_untyped_defs = true` sur `src/`.
- **pytest** pour les tests. Coverage minimum 80% sur `src/features/`, `src/backtest/`, `src/models/`.
- **polars** par défaut pour toute manipulation de DataFrame. Pandas uniquement si une dépendance l'impose.
- **pytorch-lightning** pour tout modèle DL.
- **mlflow** pour le tracking. Toute run d'entraînement ou de backtest est loggée.

### Style de code

- **Type hints obligatoires** sur toute fonction publique.
- **Docstrings format Google** (Args, Returns, Raises) sur toute fonction publique.
- **Pas de `print`.** Utiliser `loguru`.
- **Pas de chemin en dur.** Passer par `src/config/paths.py`.
- **Pas de magic number.** Seuils, horizons, périodes → `src/config/constants.py` ou YAML.
- **Dataclasses ou Pydantic** pour toute structure de données stable. Jamais de `dict` flottant.
- **Enums** pour les ensembles fermés (symboles, timeframes, exchanges, side d'ordre).

### Reproductibilité

- **Seed fixé** en tête de tout script d'entraînement : `np.random.seed`, `torch.manual_seed`, `random.seed`. Constante `DEFAULT_SEED = 42`.
- **Timestamps UTC partout.** Jamais de local time.
- **Pas d'I/O dans les tests** sauf vers `tmp_path` de pytest.

### Les trois règles intangibles

**Règle 1 — Zéro leakage.** Toute feature à l'instant `t` utilise uniquement des données strictement antérieures à `t`. Pas de `shift(-1)`, pas de `rolling().mean()` centré, pas de normalisation fit sur le dataset complet. Les normalisations se fit sur **train** uniquement et s'appliquent via `transform` sur val/test. Le module `src/features/audit.py` audite chaque build.

**Règle 2 — Coûts intégrés dès le jour un.** Aucune métrique ne s'affiche en brut. Toutes les perfs sont **nettes** de frais + slippage + funding. Constantes par défaut dans `src/config/costs.py` :
- `taker_fee_bps = 7.5`
- `maker_fee_bps = 2.0`
- `slippage_bps_min = 2.0`
- `funding_rate_default = 0.0001`

**Règle 3 — Comparaison forcée à la baseline.** Tout modèle livré est comparé automatiquement à Buy & Hold et à LightGBM. Un modèle qui ne bat pas LGBM est documenté comme tel — pas caché ni excusé.

### Workflow

- **Une tâche = un commit** avec message `TASK-V1-XX: <titre>`.
- Le commit inclut : code + tests + mise à jour `CHANGELOG.md`.
- Vérifier que `make lint`, `make type`, `make test` passent avant de committer.

---

## 2. Arborescence V1 cible

Construire progressivement. Ne créer les dossiers qu'au moment où une tâche les peuple.

```
crypto-dl-trading/
├── .github/
│   └── workflows/
│       └── ci.yml
├── configs/
│   ├── datasets/
│   │   └── feature_store_v1.yaml
│   ├── models/
│   │   ├── lstm_v1.yaml
│   │   └── transformer_v1.yaml
│   └── backtests/
│       └── default.yaml
├── data/                              # gitignored
│   ├── raw/
│   ├── processed/
│   │   ├── ohlcv/
│   │   └── feature_store/
│   └── _cache/
├── notebooks/
│   ├── _template.ipynb
│   ├── V1_demo_buyhold.ipynb
│   └── V1_eda_quality.ipynb
├── reports/
│   ├── V1_demo_buyhold.png
│   ├── V1_data_quality.html
│   ├── V1_baselines.html
│   ├── V1_final_report.html
│   └── V1_research_report.md
├── scripts/
│   ├── fetch_ohlcv.py
│   ├── demo_buyhold.py
│   ├── run_baseline_buyhold.py
│   ├── run_baseline_rules.py
│   ├── run_baseline_lgbm.py
│   ├── train_lstm.py
│   ├── train_transformer.py
│   ├── walk_forward_final.py
│   ├── generate_baseline_report.py
│   └── generate_final_report.py
├── src/
│   ├── __init__.py
│   ├── config/
│   │   ├── __init__.py
│   │   ├── paths.py
│   │   ├── constants.py
│   │   ├── costs.py
│   │   ├── settings.py
│   │   └── logging.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── exceptions.py
│   │   ├── ingestion/
│   │   │   ├── __init__.py
│   │   │   └── ccxt_ohlcv.py
│   │   ├── cleaning/
│   │   │   ├── __init__.py
│   │   │   ├── align.py
│   │   │   └── gaps.py
│   │   └── loaders.py
│   ├── features/
│   │   ├── __init__.py
│   │   ├── basic.py
│   │   ├── momentum.py
│   │   ├── volatility.py
│   │   ├── volume.py
│   │   ├── pipeline.py
│   │   └── audit.py
│   ├── labels/
│   │   ├── __init__.py
│   │   ├── direction.py
│   │   ├── triple_barrier.py
│   │   └── volatility_target.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── baselines/
│   │   │   ├── __init__.py
│   │   │   ├── buyhold.py
│   │   │   ├── rules.py
│   │   │   └── lgbm_baseline.py
│   │   ├── lstm/
│   │   │   ├── __init__.py
│   │   │   └── model.py
│   │   ├── transformer/
│   │   │   ├── __init__.py
│   │   │   └── model.py
│   │   └── ensemble.py
│   ├── training/
│   │   ├── __init__.py
│   │   └── datasets.py
│   ├── backtest/
│   │   ├── __init__.py
│   │   ├── orders.py
│   │   ├── portfolio.py
│   │   ├── engine.py
│   │   ├── fees.py
│   │   ├── slippage.py
│   │   ├── metrics.py
│   │   └── reporting.py
│   ├── validation/
│   │   ├── __init__.py
│   │   ├── splits.py
│   │   └── walk_forward.py
│   └── tracking/
│       ├── __init__.py
│       └── mlflow_utils.py
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── unit/
│   │   ├── __init__.py
│   │   ├── config/
│   │   ├── data/
│   │   │   └── ingestion/
│   │   ├── features/
│   │   ├── labels/
│   │   ├── backtest/
│   │   ├── models/
│   │   │   └── baselines/
│   │   ├── training/
│   │   ├── validation/
│   │   └── tracking/
│   ├── integration/
│   └── fixtures/
│       ├── ohlcv_toy.py
│       └── mini_panel/
├── pyproject.toml
├── Makefile
├── CHANGELOG.md
└── README.md
```

---

## 3. Backlog V1 — tâche par tâche

### Phase V1-P0 — Setup & cadrage technique

---

#### TASK-V1-01 — Initialisation du repo et de l'environnement uv

**Prérequis :** aucun.
**Fichiers à créer :** `pyproject.toml`, `.gitignore`, `.python-version`, `README.md` minimal, structure de dossiers vide avec `__init__.py` et `.gitkeep`.

**Spécification :**
- Projet nommé `crypto-dl-trading`, Python 3.11.
- `[project.dependencies]` : polars, pandas, numpy, pyarrow, pydantic, pydantic-settings, pyyaml, loguru, ccxt, httpx, python-dotenv, tenacity, joblib.
- `[dependency-groups.ml]` : scikit-learn, lightgbm, optuna, mlflow.
- `[dependency-groups.dl]` : torch (CPU par défaut), pytorch-lightning, torchmetrics.
- `[dependency-groups.dev]` : pytest, pytest-cov, pytest-timeout, ruff, mypy, pre-commit, ipykernel, jupyter, matplotlib, plotly, jinja2.
- `[tool.ruff]` : `line-length = 100`, `select = ["E", "F", "I", "B", "UP", "N"]`.
- `[tool.mypy]` : `python_version = "3.11"`, `disallow_untyped_defs = true` pour `src/`.
- `.gitignore` : Python standard + `data/raw/`, `data/processed/`, `data/_cache/`, `mlruns/`, `logs/`, `.env`, `htmlcov/`.

**Critère d'acceptation :** `uv sync` installe sans erreur ; `uv run python -c "import polars, torch, lightgbm, mlflow"` fonctionne.

**Commandes de validation :**
```bash
uv sync
uv run python -c "import polars, torch, lightgbm, mlflow; print('OK')"
```

---

#### TASK-V1-02 — Configuration centralisée

**Prérequis :** TASK-V1-01.
**Fichiers à créer :** `src/config/paths.py`, `src/config/constants.py`, `src/config/costs.py`, `src/config/settings.py`, `tests/unit/config/test_config.py`.

**Classes/fonctions clés :**

```python
# paths.py
class Paths(BaseModel):
    """Central path configuration. REPO_ROOT detected dynamically."""
    REPO_ROOT: Path
    DATA_RAW: Path
    DATA_PROCESSED: Path
    MLRUNS: Path
    REPORTS: Path
    CONFIGS: Path
    LOGS: Path

PATHS = Paths(...)  # singleton

# constants.py
class Symbol(str, Enum):
    BTC_USDT = "BTC/USDT"
    ETH_USDT = "ETH/USDT"

class Timeframe(str, Enum):
    H1 = "1h"
    H4 = "4h"
    D1 = "1d"

class Exchange(str, Enum):
    BINANCE = "binance"

HORIZON_24H = 24
HORIZON_72H = 72
DEFAULT_SEED = 42

# costs.py
@dataclass(frozen=True)
class TradingCosts:
    taker_fee_bps: float = 7.5
    maker_fee_bps: float = 2.0
    slippage_bps_min: float = 2.0
    funding_rate_default: float = 0.0001

DEFAULT_COSTS = TradingCosts()
def load_costs_from_yaml(path: Path) -> TradingCosts: ...

# settings.py
class Settings(BaseSettings):
    binance_api_key: str = ""
    mlflow_tracking_uri: str = ...  # default file://PATHS.MLRUNS
    log_level: str = "INFO"
    model_config = SettingsConfigDict(env_file=".env")
```

**Tests attendus :** `test_paths_resolve` (REPO_ROOT existe, sous-dossiers calculés), `test_constants_values` (enums itérables), `test_costs_defaults` (valeurs par défaut), `test_settings_reads_env` (monkeypatch).

**Commandes de validation :**
```bash
uv run pytest tests/unit/config/ -v
```

---

#### TASK-V1-03 — Logging structuré et utilitaires MLflow

**Prérequis :** TASK-V1-02.
**Fichiers à créer :** `src/config/logging.py`, `src/tracking/mlflow_utils.py`, `tests/unit/tracking/test_mlflow_utils.py`.

**Classes/fonctions clés :**

```python
# logging.py
def setup_logging(level: str = "INFO") -> None:
    """Configure loguru: stdout + rotating file in PATHS.LOGS."""

# mlflow_utils.py
@contextmanager
def mlflow_run(experiment_name: str, run_name: str | None = None,
               tags: dict[str, str] | None = None) -> Iterator[mlflow.ActiveRun]:
    """Create/reuse experiment, log seed + git SHA + hostname, yield run."""

def log_dict_as_params(params: dict, prefix: str = "") -> None:
    """Flatten nested dict and log via mlflow.log_params."""
```

**Tests attendus :** `test_setup_logging_creates_file`, `test_mlflow_run_logs_params` (avec `tmp_path` comme tracking URI).

**Commandes de validation :**
```bash
uv run pytest tests/unit/tracking/ -v
```

---

#### TASK-V1-04 — Pre-commit + CI GitHub Actions

**Prérequis :** TASK-V1-03.
**Fichiers à créer :** `.pre-commit-config.yaml`, `.github/workflows/ci.yml`.

**Spécification :**
- Pre-commit hooks : ruff check, ruff format, mypy `src/`, pytest `tests/unit/ --timeout=30`, check-yaml, end-of-file-fixer, trailing-whitespace.
- CI : push + PR vers `main` → uv sync → ruff check → mypy src → pytest --cov=src --cov-fail-under=80. Python 3.11. Cache uv.
- Badge CI dans `README.md`.

**Commandes de validation :**
```bash
uv run pre-commit run --all-files
# Push to branch → verify CI green
```

---

#### TASK-V1-05 — Makefile et template notebook

**Prérequis :** TASK-V1-04.
**Fichiers à créer :** `Makefile`, `notebooks/_template.ipynb`.

**Cibles Makefile :**
```makefile
.PHONY: help install lint format type test test-cov clean dataset-demo audit features report-baselines report-final

help:           ## Show available commands
install:        ## Install dependencies via uv
lint:           ## Run ruff check
format:         ## Run ruff format
type:           ## Run mypy on src/
test:           ## Run pytest
test-cov:       ## Run pytest with coverage
clean:          ## Remove caches and build artifacts
dataset-demo:   ## Fetch 1 month BTC H1 demo data
audit:          ## Run anti-leakage audit
features:       ## Build feature store
report-baselines: ## Generate baselines comparison report
report-final:   ## Generate final V1 report
```

**Template notebook :** 4 cellules — (1) markdown titre+date+objectif, (2) imports (polars, numpy, matplotlib, seed, setup_logging, PATHS), (3) "Data loading", (4) "Analysis".

**Commandes de validation :**
```bash
make help
make test
```

---

#### TASK-V1-06 — Pipeline démo end-to-end

**Prérequis :** TASK-V1-05.
**Fichiers à créer :** `scripts/fetch_ohlcv.py`, `scripts/demo_buyhold.py`, `notebooks/V1_demo_buyhold.ipynb`, `tests/unit/scripts/test_equity_calc.py`.

**Spécification :**
- `scripts/fetch_ohlcv.py` : CLI (argparse ou typer) — `--symbol BTC/USDT --timeframe 1h --since 30d --exchange binance`. Pagine via ccxt, écrit parquet dans `PATHS.DATA_RAW`. Schema strict `(ts datetime UTC, open, high, low, close, volume f64)`.
- `scripts/demo_buyhold.py` : lit parquet, calcule equity buy & hold (1 USD au premier close), sauve PNG `reports/V1_demo_buyhold.png`, logge MLflow (experiment `V1_demo`).
- Tests unitaires sur calcul equity et max drawdown (fonctions pures, pas d'I/O).

**Critère d'acceptation :** le Quickstart produit le PNG en < 10 min (réseau compris).

**Commandes de validation :**
```bash
make dataset-demo
uv run python scripts/demo_buyhold.py
# → reports/V1_demo_buyhold.png exists
# → MLflow run logged
uv run pytest tests/unit/scripts/ -v
```

---

### Phase V1-P1 — Data foundation

---

#### TASK-V1-07 — Ingestion OHLCV multi-actif via ccxt

**Prérequis :** TASK-V1-06.
**Fichiers à créer :** `src/data/ingestion/ccxt_ohlcv.py`, `src/data/exceptions.py`, `tests/unit/data/ingestion/test_ccxt_ohlcv.py`, `tests/fixtures/ohlcv_toy.py`.

**Classes/fonctions clés :**

```python
# exceptions.py
class DataIntegrityError(Exception): ...
class DataNotFoundError(Exception): ...

# ccxt_ohlcv.py
@dataclass
class OHLCVFetchRequest:
    exchange: Exchange
    symbol: str
    timeframe: Timeframe
    since: datetime
    until: datetime | None = None

class CCXTOHLCVFetcher:
    def __init__(self, exchange: Exchange, rate_limit: bool = True): ...
    def fetch(self, request: OHLCVFetchRequest) -> pl.DataFrame: ...

def save_parquet(df: pl.DataFrame, request: OHLCVFetchRequest) -> Path: ...
```

**Invariants assertés avant save :**
- Pas de `ts` dupliqué
- `ts` strictement monotone croissant
- `high >= low`, `high >= open`, `high >= close`
- `low <= open`, `low <= close`
- `volume >= 0`
- Violation → `DataIntegrityError`

**Tests attendus :**
- `test_pagination` : fixture avec 2500 bougies, vérifie pagination correcte
- `test_retry_rate_limit` : mock ccxt.RateLimitExceeded → retry
- `test_invariants_pass` : données propres → OK
- `test_invariants_fail_duplicate_ts` : → DataIntegrityError
- `test_invariants_fail_high_lt_low` : → DataIntegrityError
- `test_parquet_metadata` : fichier contient `fetched_at`, `source_version`
- `test_idempotent` : fetch 2× → même résultat

**Commandes de validation :**
```bash
uv run pytest tests/unit/data/ingestion/ -v
```

---

#### TASK-V1-08 — Cleaning et alignement UTC

**Prérequis :** TASK-V1-07.
**Fichiers à créer :** `src/data/cleaning/align.py`, `src/data/cleaning/gaps.py`, `tests/unit/data/cleaning/test_cleaning.py`.

**Classes/fonctions clés :**

```python
# align.py
def build_h1_grid(start: datetime, end: datetime) -> pl.DataFrame: ...
def align_to_grid(df: pl.DataFrame, grid: pl.DataFrame, ts_col: str = "ts") -> pl.DataFrame: ...

# gaps.py
@dataclass(frozen=True)
class Gap:
    start_ts: datetime
    end_ts: datetime
    duration_hours: int

@dataclass
class GapReport:
    n_gaps: int
    total_missing_hours: int
    coverage_pct: float

def detect_gaps(df: pl.DataFrame, freq: str = "1h") -> list[Gap]: ...

def fill_strategy(
    df: pl.DataFrame,
    col: str,
    strategy: Literal["ffill", "zero", "interp_linear", "leave_null"],
    max_hours: int = 24,
) -> pl.DataFrame:
    """Fill gaps. Adds {col}_is_imputed (bool) and {col}_imputed_age_hours (i64)."""

def report_gaps(df: pl.DataFrame) -> GapReport: ...
```

**Politique de fill documentée dans le module :**
- OHLCV : gaps > 2h = warning logué, pas de fill (leave_null)
- Futures features (V2) : ffill max 8h

**Tests attendus :**
- `test_build_h1_grid` : bornes incluses, pas de trou
- `test_align_to_grid` : left-join correct, NaN aux bons endroits
- `test_detect_gaps_synthetic` : feed avec 3 trous → 3 Gap détectés
- `test_fill_ffill_respects_max_hours` : gap 25h, max_hours=24 → dernière heure reste null
- `test_fill_adds_imputed_columns` : `_is_imputed` et `_imputed_age_hours` présents
- `test_coverage_pct` : 95% attendu sur feed avec 5% trous

---

#### TASK-V1-09 — Loaders unifiés

**Prérequis :** TASK-V1-08.
**Fichiers à créer :** `src/data/loaders.py`, `tests/unit/data/test_loaders.py`, `tests/fixtures/mini_panel/`.

**Classes/fonctions clés :**

```python
def load_ohlcv(
    symbol: Symbol, timeframe: Timeframe,
    start: datetime | None = None, end: datetime | None = None,
) -> pl.DataFrame:
    """Load from PATHS.DATA_PROCESSED / 'ohlcv'. Raises DataNotFoundError if absent."""

def load_panel(
    symbols: list[Symbol], timeframe: Timeframe,
    start: datetime | None = None, end: datetime | None = None,
) -> pl.DataFrame:
    """Long-format (ts, symbol, open, high, low, close, volume). Concat vertical."""
```

Cache disque via `joblib.Memory` dans `PATHS.DATA_PROCESSED / "_cache"`.

**Tests attendus :**
- `test_load_ohlcv_returns_correct_schema`
- `test_load_ohlcv_not_found_raises`
- `test_load_panel_multi_symbol` : 2 symboles → df avec colonne `symbol`
- `test_cache_hit` : 2e appel plus rapide

---

#### TASK-V1-10 — Labels direction + triple barrier

**Prérequis :** TASK-V1-09.
**Fichiers à créer :** `src/labels/direction.py`, `src/labels/triple_barrier.py`, `src/labels/volatility_target.py`, `tests/unit/labels/test_labels.py`.

**Classes/fonctions clés :**

```python
# direction.py
def label_direction(
    df: pl.DataFrame,
    horizon_bars: int,
    threshold_up: float = 0.0,
    threshold_down: float | None = None,
) -> pl.DataFrame:
    """Returns df with label_dir_h{h} (i8), fwd_logret_h{h} (f64), label_is_valid_h{h} (bool)."""

# triple_barrier.py
def label_triple_barrier(
    df: pl.DataFrame,
    horizon_bars: int,
    tp_mult: float,
    sl_mult: float,
    volatility_col: str = "atr_24h",
) -> pl.DataFrame:
    """Vectorized numpy implementation. Returns label_tb_*, label_tb_hit_bar_*, label_tb_return_*."""

# volatility_target.py
def realized_volatility(
    df: pl.DataFrame,
    window_bars: int,
    method: Literal["std", "parkinson", "garman_klass"] = "std",
) -> pl.DataFrame:
```

**Tests attendus :**
- `test_direction_symmetric_threshold` : threshold_down = -threshold_up par défaut
- `test_direction_last_h_bars_invalid` : `label_is_valid` False sur les h dernières lignes
- `test_triple_barrier_tp_first` : prix monte directement → label +1
- `test_triple_barrier_sl_first` : prix descend directement → label -1
- `test_triple_barrier_timeout` : prix plat → label 0
- `test_triple_barrier_vectorized_matches_loop` : résultat identique à implémentation naïve
- `test_no_future_leak_direction` : masquer N dernières lignes d'entrée → labels changent
- `test_no_future_leak_triple_barrier` : idem
- `test_realized_vol_constant_series` : vol = 0 sur série constante

---

#### TASK-V1-11 — Audit anti-leakage

**Prérequis :** TASK-V1-10.
**Fichiers à créer :** `src/features/audit.py`, `tests/unit/features/test_audit.py`.

**Classes/fonctions clés :**

```python
@dataclass
class LeakageCheck:
    name: str
    passed: bool
    details: str

@dataclass
class LeakageReport:
    checks: list[LeakageCheck]
    has_violations: bool

def audit_no_future_peek(
    df: pl.DataFrame, feature_cols: list[str], ts_col: str = "ts",
) -> LeakageReport:
    """On 100 random rows, recompute each feature masking t+1..T. Flag if value at t changes."""

def audit_label_leakage(
    df: pl.DataFrame, label_cols: list[str], feature_cols: list[str],
) -> LeakageReport:
    """Pearson + mutual_info between feature(t) and label(t). |corr| > 0.95 → red."""

def audit_time_monotonicity(df: pl.DataFrame, ts_col: str = "ts") -> LeakageReport:
    """No duplicates, strictly increasing, regular grid."""

def run_full_audit(feature_store_path: Path) -> LeakageReport:
    """Orchestrator. Saves JSON in reports/audit/. Exit code 1 if red violations."""
```

Cible Makefile : `make audit` → appelle `run_full_audit`.

**Tests attendus — injections qui doivent être détectées :**
- `test_audit_detects_shift_minus_1` : `close.shift(-1)` comme feature → violation
- `test_audit_detects_label_as_feature` : label dupliqué en feature → violation
- `test_audit_detects_duplicate_ts` : ts dupliqué → violation
- `test_audit_passes_clean_data` : données propres → 0 violation

---

#### TASK-V1-12 — Splits temporels

**Prérequis :** TASK-V1-11.
**Fichiers à créer :** `src/validation/splits.py`, `tests/unit/validation/test_splits.py`.

**Classes/fonctions clés :**

```python
@dataclass(frozen=True)
class TemporalSplit:
    train_start: datetime
    train_end: datetime
    val_start: datetime
    val_end: datetime
    test_start: datetime
    test_end: datetime
    fold_id: int

    def __post_init__(self):
        assert self.train_end < self.val_start
        assert self.val_end < self.test_start

def simple_chronological_split(
    df: pl.DataFrame, train_pct: float = 0.7, val_pct: float = 0.15, embargo_bars: int = 24,
) -> TemporalSplit: ...

def walk_forward_expanding(
    df: pl.DataFrame, n_folds: int = 5, min_train_bars: int = 8760,
    val_bars: int = 2190, test_bars: int = 2190, embargo_bars: int = 24,
) -> list[TemporalSplit]: ...

def walk_forward_rolling(
    df: pl.DataFrame, n_folds: int = 5, train_bars: int = 8760,
    val_bars: int = 2190, test_bars: int = 2190, embargo_bars: int = 24,
) -> list[TemporalSplit]: ...

def split_dataframe(
    df: pl.DataFrame, split: TemporalSplit, ts_col: str = "ts",
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]: ...
```

**Tests attendus :**
- `test_split_bounds_coherent` : train_end < val_start < val_end < test_start
- `test_embargo_respected` : gap entre partitions ≥ embargo_bars
- `test_no_overlap` : aucune ligne dans 2 partitions
- `test_no_rows_lost` : somme des lignes = total (modulo embargo)
- `test_expanding_folds_grow` : train de fold i+1 ≥ train de fold i

---

#### TASK-V1-13 — Notebook EDA et rapport qualité

**Prérequis :** TASK-V1-12.
**Fichiers à créer :** `notebooks/V1_eda_quality.ipynb`, cible Makefile `make eda`.

**Sections obligatoires :**
1. Chargement panel BTC+ETH période complète
2. Couverture temporelle heatmap année×mois
3. Distributions log-returns par année
4. Volatilité réalisée rolling 30j BTC vs ETH
5. Corrélation BTC/ETH rolling
6. Outliers flaggés `|log_return| > 5·MAD`
7. Labels distribution par classe
8. 10 takeaways rédigés

Export HTML : `jupyter nbconvert --to html` → `reports/V1_data_quality.html`

**Script pour reconstruire le dataset complet :**
Mettre à jour `scripts/fetch_ohlcv.py` pour supporter `--since 2021-01-01` et multi-symbole. Mettre à jour `Makefile` : `make dataset` appelle fetch + clean + labels.

---

### Phase V1-P2 — Backtest engine & baselines

---

#### TASK-V1-14 — Structures de données du backtest

**Prérequis :** TASK-V1-13 (Gate V1-P1 passée).
**Fichiers à créer :** `src/backtest/orders.py`, `src/backtest/portfolio.py`, `tests/unit/backtest/test_orders.py`, `tests/unit/backtest/test_portfolio.py`.

**Classes/fonctions clés :**

```python
# orders.py
class OrderSide(str, Enum): BUY = "BUY"; SELL = "SELL"
class OrderType(str, Enum): MARKET = "MARKET"; LIMIT = "LIMIT"; STOP_MARKET = "STOP_MARKET"
class OrderStatus(str, Enum): PENDING = "PENDING"; FILLED = "FILLED"; CANCELLED = "CANCELLED"

@dataclass(frozen=True)
class Order:
    id: str; ts_created: datetime; symbol: str; side: OrderSide; type: OrderType
    qty: float; limit_price: float | None = None; stop_price: float | None = None

@dataclass(frozen=True)
class Fill:
    order_id: str; ts_filled: datetime; price: float; qty: float
    fee_paid: float; slippage_bps: float

@dataclass
class Trade:
    id: str; symbol: str; side: OrderSide; qty: float
    entry_fill: Fill; exit_fill: Fill | None = None
    status: str = "open"; reason_close: str | None = None

# portfolio.py
@dataclass
class Position:
    symbol: str; qty_net: float; avg_entry_price: float
    realized_pnl: float; unrealized_pnl: float; last_mark_price: float

class Portfolio:
    def __init__(self, initial_cash_usd: float, costs: TradingCosts): ...
    def apply_fill(self, fill: Fill, side: OrderSide) -> None: ...
    def mark_to_market(self, prices: dict[str, float]) -> None: ...
    def equity(self) -> float: ...
    def to_snapshot(self) -> PortfolioSnapshot: ...
```

**Tests attendus :**
- `test_round_trip_buy_sell` : buy 1 BTC @ 50000, sell @ 55000, PnL net = 5000 - fees
- `test_partial_fill` : fill partiel met à jour qty correctement
- `test_mark_to_market` : unrealized PnL reflète le prix courant
- `test_equity_invariant` : equity = cash + sum(unrealized)

---

#### TASK-V1-15 — Engine event-driven core

**Prérequis :** TASK-V1-14.
**Fichiers à créer :** `src/backtest/engine.py`, `tests/unit/backtest/test_engine.py`.

**Classes/fonctions clés :**

```python
class Strategy(Protocol):
    def on_bar(self, ts: datetime, bar: dict, portfolio: Portfolio,
               pending_orders: list[Order]) -> list[Order]: ...

@dataclass
class BacktestResult:
    equity_curve: pl.DataFrame  # (ts, equity, cash, unrealized, realized)
    trades: list[Trade]
    orders: list[Order]
    fills: list[Fill]
    metadata: dict

class BacktestEngine:
    def __init__(self, data: pl.DataFrame, strategy: Strategy, costs: TradingCosts,
                 slippage_model: SlippageModel, initial_cash: float = 10_000.0,
                 execution_delay_bars: int = 1): ...
    def run(self) -> BacktestResult: ...
```

**Logique de matching :**
- À `t`, la strategy voit la bar fermée à `t` et les données antérieures.
- Les ordres pending sont matchés sur la bar `t + execution_delay_bars`.
- MARKET → fill à l'open de `t+delay` + slippage.
- LIMIT → fill si `low <= limit` (buy) ou `high >= limit` (sell).
- STOP_MARKET → déclenché si le seuil est traversé.

**Invariants de fin de run :**
- `equity_final == cash_final + sum(unrealized_final) ± 1e-6`
- Violation → `BacktestInvariantError`

**Tests attendus :**
- `test_buy_at_t0_sell_at_tn` : stratégie simple, PnL vérifié
- `test_limit_never_touched` : limit trop agressive → pas de fill
- `test_execution_delay` : signal à t → fill à t+1
- `test_reproducibility` : même seed → même equity curve
- `test_invariant_check` : equity cohérente en fin de run

---

#### TASK-V1-16 — Modèles de slippage et frais

**Prérequis :** TASK-V1-15.
**Fichiers à créer :** `src/backtest/fees.py`, `src/backtest/slippage.py`, `tests/unit/backtest/test_fees_slippage.py`.

**Classes/fonctions clés :**

```python
# fees.py
class FeeModel:
    def __init__(self, costs: TradingCosts): ...
    def fee(self, fill: Fill, order_type: OrderType) -> float:
        """MARKET → taker. LIMIT → maker if posted, taker if crossing."""

# slippage.py
class SlippageModel(Protocol):
    def slippage_bps(self, bar: dict, order: Order, qty: float) -> float: ...

class ConstantSlippage:
    def __init__(self, bps: float = 2.0): ...

class VolatilityAwareSlippage:
    def __init__(self, min_bps: float = 2.0, k_vol: float = 0.5): ...
    def slippage_bps(self, bar, order, qty) -> float:
        """bps = min_bps + k_vol * atr_bps_rolling"""
```

Défaut en production : `VolatilityAwareSlippage`.

**Tests attendus :**
- `test_fee_market_is_taker`
- `test_fee_limit_is_maker`
- `test_slippage_always_unfavorable` : slippage augmente le prix d'achat, diminue le prix de vente
- `test_vol_aware_increases_with_atr`

---

#### TASK-V1-17 — Métriques de performance

**Prérequis :** TASK-V1-16.
**Fichiers à créer :** `src/backtest/metrics.py`, `tests/unit/backtest/test_metrics.py`.

**Fonctions clés :**

```python
def total_return(ec: pl.DataFrame) -> float: ...
def cagr(ec: pl.DataFrame) -> float: ...
def sharpe_ratio(ec: pl.DataFrame, freq_per_year: int = 8760, rf: float = 0.0) -> float: ...
def sortino_ratio(ec: pl.DataFrame, freq_per_year: int = 8760) -> float: ...
def max_drawdown(ec: pl.DataFrame) -> tuple[float, datetime, datetime]: ...
def calmar_ratio(ec: pl.DataFrame) -> float: ...
def profit_factor(trades: list[Trade]) -> float: ...
def win_rate(trades: list[Trade]) -> float: ...
def compute_all(result: BacktestResult) -> PerformanceReport: ...
```

`PerformanceReport` = dataclass Pydantic avec tous les champs ci-dessus.

**Tests attendus :**
- `test_sharpe_constant_return` : série à rendement constant → Sharpe théorique calculable
- `test_max_drawdown_v_shape` : série en V → DD correct
- `test_profit_factor_winning_set` : PF > 1 sur trades gagnants uniquement
- `test_calmar_negative_cagr` : Calmar négatif si CAGR négatif

---

#### TASK-V1-18 — Baseline Buy & Hold

**Prérequis :** TASK-V1-17.
**Fichiers à créer :** `src/models/baselines/buyhold.py`, `scripts/run_baseline_buyhold.py`.

```python
class BuyHoldStrategy:
    """At first bar → MARKET BUY 99% cash. Hold forever."""
    def __init__(self, symbol: str): ...
    def on_bar(self, ts, bar, portfolio, pending_orders) -> list[Order]: ...
```

Script CLI : `--symbol, --start, --end, --initial-cash`. Exécute engine, logge MLflow (experiment `V1_baselines`).
Run systématique BTC + ETH sur 2021-01-01 → dernier mois complet.

---

#### TASK-V1-19 — Baselines règles classiques

**Prérequis :** TASK-V1-18.
**Fichiers à créer :** `src/models/baselines/rules.py`, `scripts/run_baseline_rules.py`, `tests/unit/models/baselines/test_rules.py`.

```python
class DonchianBreakout:
    """Long if close > max(high[-entry:-1]). Exit if close < min(low[-exit:-1])."""
    def __init__(self, entry_lookback: int = 55, exit_lookback: int = 20, symbol: str = ...): ...

class MovingAverageCross:
    """Long if MA_fast > MA_slow, short at inverse."""
    def __init__(self, fast: int = 20, slow: int = 100, symbol: str = ...): ...

class RSIMeanReversion:
    """Long when RSI crosses above 30 from below. Exit when RSI > 70."""
    def __init__(self, period: int = 14, oversold: int = 30, overbought: int = 70, symbol: str = ...): ...
```

Sizing : 95% du cash par trade. Pas de stops explicites.

**Tests attendus :**
- `test_donchian_monotone_up` : série croissante → signal long au bon t
- `test_ma_cross_known_crossover` : croisement connu → signal au t+1
- `test_rsi_manual_calc` : RSI calculé manuellement → signal correct

---

#### TASK-V1-20 — Baseline LightGBM direction 24h

**Prérequis :** TASK-V1-19.
**Fichiers à créer :** `src/features/basic.py`, `src/models/baselines/lgbm_baseline.py`, `scripts/run_baseline_lgbm.py`, `tests/unit/models/baselines/test_lgbm.py`.

**Features basiques (`basic.py`) :**
```python
def compute_basic_features(df_ohlcv: pl.DataFrame) -> pl.DataFrame:
    """log_return_1h, log_return_4h, log_return_24h, volatility_24h, volatility_168h,
    atr_14, rsi_14, volume_zscore_24h, volume_zscore_168h, hour_of_day, day_of_week.
    Each feature strictly causal."""
```

**LightGBM baseline :**
```python
class LGBMDirectionBaseline:
    def __init__(self, symbol: str, horizon_bars: int = 24): ...
    def fit(self, df_train: pl.DataFrame, label_col: str) -> None: ...
    def predict_proba(self, df: pl.DataFrame) -> pl.Series: ...
    def save(self, path: Path) -> None: ...
    def load(self, path: Path) -> None: ...

class LGBMStrategy:
    """Wraps LGBMDirectionBaseline for BacktestEngine."""
    def __init__(self, model: LGBMDirectionBaseline, threshold_long: float = 0.55,
                 threshold_short: float = 0.45): ...
```

Script : walk-forward expanding 5 folds, fit train, backtest test. Logge MLflow : AUC par fold, Sharpe par fold, feature_importance.

**Note :** Si AUC < 0.52, documenter honnêtement. Vérifier que l'audit leakage est propre. Ce n'est pas bloquant si le pipeline est correct.

**Tests attendus :**
- `test_basic_features_are_causal` : audit leakage via `audit.py`
- `test_lgbm_fits_and_predicts` : fixture mini → proba entre 0 et 1
- `test_strategy_signals_respect_thresholds`

---

#### TASK-V1-21 — Rapport HTML comparatif baselines

**Prérequis :** TASK-V1-20.
**Fichiers à créer :** `src/backtest/reporting.py`, `scripts/generate_baseline_report.py`.

```python
def compare_backtests(
    results: dict[str, BacktestResult], output_path: Path,
) -> None:
    """Generate self-contained HTML report (plotly JS inline) with:
    - Summary table (Sharpe, Sortino, Calmar, MaxDD, PF, WinRate, Turnover)
    - Equity curves normalized to 100
    - Drawdown underwater plot
    - Monthly heatmap
    """
```

Template jinja2 dans `src/backtest/templates/report.html.j2`.
Cible Makefile : `make report-baselines`.

---

### Phase V1-P3 — Features & modèles DL

---

#### TASK-V1-22 — Features momentum multi-échelles

**Prérequis :** TASK-V1-21 (Gate V1-P2 passée).
**Fichiers à créer :** `src/features/momentum.py`, `tests/unit/features/test_momentum.py`.

```python
def compute_momentum_features(df_ohlcv: pl.DataFrame) -> pl.DataFrame:
    """For each horizon H ∈ {1, 4, 24, 168, 720} bars:
    - log_return_{H}h, simple_return_{H}h, roc_zscore_{H}h
    Composites:
    - macd_line, macd_signal, macd_hist
    - momentum_14
    - price_accel (log_return_24h - log_return_24h.shift(24))
    - distance_from_max_30d, distance_from_min_30d
    - time_since_new_high_30d (nb bars)
    All strictly causal. No side effects."""
```

**Tests attendus :**
- `test_log_return_matches_manual` : calcul manuel sur 5 bougies
- `test_causality` : masquer N dernières lignes → features nulles ou identiques
- `test_macd_matches_reference` : compare à pandas-ta, tolérance 1e-6

---

#### TASK-V1-23 — Features volatilité

**Prérequis :** TASK-V1-22.
**Fichiers à créer :** `src/features/volatility.py`, `tests/unit/features/test_volatility.py`.

```python
def compute_volatility_features(df_ohlcv: pl.DataFrame) -> pl.DataFrame:
    """atr_{14,24,168}, realized_vol_std_{24,168}h, parkinson_vol_{24,168}h,
    garman_klass_vol_{24,168}h, vol_of_vol_30d,
    vol_regime_flag (1 if > Q80 rolling 90d, -1 if < Q20, 0 else),
    vol_term_structure (vol_24h / vol_168h).
    Quantiles strictly causal."""
```

**Tests attendus :**
- `test_atr_matches_pandas_ta` : tolérance 1e-6
- `test_parkinson_constant_vol` : vol connue sur série synthétique
- `test_vol_regime_flag_causal` : audit leakage
- `test_vol_term_structure_ratio`

---

#### TASK-V1-24 — Features volume

**Prérequis :** TASK-V1-23.
**Fichiers à créer :** `src/features/volume.py`, `tests/unit/features/test_volume.py`.

```python
def compute_volume_features(df_ohlcv: pl.DataFrame) -> pl.DataFrame:
    """volume_zscore_{24,168}, obv, obv_slope_24h,
    vwap_deviation_24h, volume_clustering_ratio (vol_24h / vol_720h),
    up_volume_ratio_24h."""
```

**Tests attendus :**
- `test_volume_zscore_manual`
- `test_obv_cumulative`
- `test_causality_all_volume_features`
- `test_up_volume_ratio_bounds` : toujours entre 0 et 1

---

#### TASK-V1-25 — Orchestrateur feature store

**Prérequis :** TASK-V1-24.
**Fichiers à créer :** `src/features/pipeline.py`, `configs/datasets/feature_store_v1.yaml`, `tests/unit/features/test_pipeline.py`.

```python
class FeatureStoreBuilder:
    def __init__(self, config: FeaturePipelineConfig): ...
    def build(self, symbol: Symbol, timeframe: Timeframe,
              start: datetime, end: datetime) -> pl.DataFrame:
        """Load OHLCV, apply each feature family, concat, add schema version."""
    def save(self, df: pl.DataFrame, symbol: Symbol) -> Path:
        """Partition: PATHS.DATA_PROCESSED / 'feature_store' / f'symbol={symbol}' / 'features.parquet'"""
    def manifest(self) -> list[FeatureDescriptor]:
        """List all features with family + function name."""
```

Config YAML spécifie familles activées, paramètres, version schema.
Audit post-build automatique : `run_full_audit` en fin de build, échec = exit 1.
Cible Makefile : `make features`.

**Tests attendus :**
- `test_builder_all_features_present` : toutes colonnes attendues
- `test_builder_schema_version`
- `test_builder_coverage_gt_99pct`
- `test_audit_runs_after_build`

---

#### TASK-V1-26 — Dataset PyTorch fenêtré

**Prérequis :** TASK-V1-25.
**Fichiers à créer :** `src/training/datasets.py`, `tests/unit/training/test_datasets.py`.

```python
class WindowedTimeSeriesDataset(Dataset):
    def __init__(self, df: pl.DataFrame, feature_cols: list[str], target_col: str,
                 window_size: int, symbol_col: str = "symbol",
                 scaler: TemporalScaler | None = None): ...
    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]: ...

class TemporalScaler:
    def fit(self, df_train: pl.DataFrame, feature_cols: list[str]) -> None:
        """Store mean/std per column on train only."""
    def transform(self, df: pl.DataFrame) -> pl.DataFrame: ...
    def save(self, path: Path) -> None: ...
    def load(self, path: Path) -> None: ...
```

**Tests attendus :**
- `test_no_window_crosses_symbol_boundary`
- `test_scaler_fit_train_only` : fit sur train, transform on val → val pas modifié si refit
- `test_determinism_seed` : same seed → same batches
- `test_target_null_excluded` : lignes avec target null pas dans dataset

---

#### TASK-V1-27 — LSTM baseline DL

**Prérequis :** TASK-V1-26.
**Fichiers à créer :** `src/models/lstm/model.py`, `scripts/train_lstm.py`, `configs/models/lstm_v1.yaml`, `tests/unit/models/test_lstm.py`.

```python
class LSTMDirectionClassifier(LightningModule):
    """2-layer LSTM(hidden=128, dropout=0.2), LayerNorm, linear head.
    Loss: CrossEntropy. Optimizer: AdamW(lr=1e-3, wd=1e-4).
    Scheduler: CosineAnnealingLR.
    Metrics: accuracy, auc_ovr, f1_macro (torchmetrics)."""
    
    def __init__(self, n_features: int, n_classes: int, hidden_size: int = 128,
                 n_layers: int = 2, dropout: float = 0.2, lr: float = 1e-3): ...
```

Config YAML : `hidden_size: 128, n_layers: 2, dropout: 0.2, lr: 1e-3, batch_size: 64, window_size: 64, max_epochs: 50, patience: 10`.

Script CLI : charge feature store, split temporel, entraîne, logge MLflow.

**Tests attendus :**
- `test_forward_shape` : input (B, T, F) → output (B, C)
- `test_reproducibility_same_seed` : 2 runs → mêmes métriques train à 1e-5

---

#### TASK-V1-28 — Transformer encoder léger

**Prérequis :** TASK-V1-27.
**Fichiers à créer :** `src/models/transformer/model.py`, `scripts/train_transformer.py`, `configs/models/transformer_v1.yaml`, `tests/unit/models/test_transformer.py`.

```python
class TemporalTransformer(LightningModule):
    """Input projection F → d_model. Sinusoidal positional encoding.
    n_layers=4 encoder layers, n_heads=4, d_model=128, d_ff=256, dropout=0.1.
    Learnable attention pooling (not mean pooling).
    CAUSAL MASK MANDATORY on self-attention (triu).
    Weighted CrossEntropy (inverse class frequency).
    AdamW + linear warmup 500 steps + cosine decay."""
    
    def __init__(self, n_features: int, n_classes: int, d_model: int = 128,
                 n_heads: int = 4, n_layers: int = 4, d_ff: int = 256,
                 dropout: float = 0.1, lr: float = 1e-4, warmup_steps: int = 500): ...
```

**Tests CRITIQUES :**
- `test_causal_mask` : remplacer données positions > t par bruit → outputs positions ≤ t inchangés (tolérance 1e-5). **Ce test bloque tout leak d'attention.**
- `test_forward_shape` : input (B, T, F) → output (B, C)
- `test_positional_encoding_distinct` : vecteurs position ≠ entre positions

---

### Phase V1-P4 — Validation & rapport final

---

#### TASK-V1-29 — Walk-forward production

**Prérequis :** TASK-V1-28 (Gate V1-P3 passée).
**Fichiers à créer :** `src/validation/walk_forward.py`, `scripts/walk_forward_final.py`, `tests/unit/validation/test_walk_forward.py`.

```python
@dataclass
class WalkForwardResult:
    fold_results: list[BacktestResult]
    oos_equity: pl.DataFrame  # concatenated OOS equity
    metrics_per_fold: list[PerformanceReport]
    median_sharpe: float
    iqr_sharpe: tuple[float, float]

def run_walk_forward(
    model_factory: Callable[[], Strategy],
    feature_store_path: Path,
    splits: list[TemporalSplit],
    backtest_config: dict,
) -> WalkForwardResult:
    """For each split: load features, filter train/val/test,
    fit scaler on train only, instantiate model (new each fold),
    train on train + early stop val, predict test → signals,
    run backtest test, collect metrics."""
```

**Tests attendus :**
- `test_wf_respects_chronology` : fold i+1 test starts after fold i test
- `test_wf_scaler_fit_train_only` : scaler stats from train only
- `test_wf_new_model_each_fold` : model is fresh at each fold

---

#### TASK-V1-30 — Ensemble multi-seed simple

**Prérequis :** TASK-V1-29.
**Fichiers à créer :** `src/models/ensemble.py`, `tests/unit/models/test_ensemble.py`.

```python
class EnsembleClassifier:
    def __init__(self, models: list, aggregation: Literal["mean", "median", "vote"] = "mean"): ...
    def predict_proba(self, X: Tensor) -> Tensor:
        """Average/median of softmax outputs across members."""
    def save(self, path: Path) -> None: ...
    def load(self, path: Path) -> None: ...
```

Seeds V1 : `[42, 1337, 7]` (3 seeds — léger pour V1).

**Tests attendus :**
- `test_mean_aggregation_correct`
- `test_median_aggregation_correct`
- `test_members_diverge` : résultats non identiques si seeds différents

---

#### TASK-V1-31 — Rapport final HTML

**Prérequis :** TASK-V1-30.
**Fichiers à créer :** `scripts/generate_final_report.py`.

Étend `src/backtest/reporting.py` pour inclure modèles DL. Rapport HTML autocontenu avec :

1. Tableau synthèse : Modèle × Sharpe × Sortino × Calmar × MaxDD × PF × WinRate × AUC
2. Equity curves superposées normalisées à 100 (BH BTC, BH ETH, Donchian, MACross, RSI, LGBM, LSTM, Transformer, Ensemble)
3. Drawdown underwater par stratégie
4. Heatmap mensuelle
5. Train vs test AUC pour modèles ML/DL (overfit check)

Cible Makefile : `make report-final`.

---

#### TASK-V1-32 — Research report

**Prérequis :** TASK-V1-31.
**Fichier à créer :** `reports/V1_research_report.md`.

Structure imposée :
1. Research Question
2. Methodology (dataset, labeling, validation, models, costs)
3. Results (table + figures)
4. Analysis (what worked, what didn't, feature importance)
5. Limitations
6. Next Steps (V2)

**Pas de maquillage.** Si le DL ne bat pas LGBM, l'écrire explicitement.

---

#### TASK-V1-33 — README professionnel et nettoyage

**Prérequis :** TASK-V1-32.
**Fichiers à mettre à jour :** `README.md`, `CHANGELOG.md`, tous les modules (docstrings, type hints).

README structure :
```markdown
# Crypto-DL-Trading
> Leakage-safe ML/DL research platform...

## Overview
## Key Features
## Results (table + figure)
## Architecture (mermaid diagram)
## Quickstart
## Tech Stack
## Limitations & Honest Assessment
## License
```

**Validation finale :**
```bash
make lint      # 0 errors
make type      # 0 errors
make test      # all pass, coverage ≥ 80%
make audit     # 0 violations
make report-final  # HTML generated
```

---

## 4. Commandes de validation globales

```bash
# Full validation sequence
make install
make lint
make type
make test
make dataset        # fetch + clean + labels (4+ years)
make audit          # 0 violations
make features       # build feature store
make report-baselines
make report-final

# Quick check
make lint && make type && make test
```

---

## 5. Ordre exact d'implémentation

```
TASK-V1-01  Init repo + uv
TASK-V1-02  Config centralisée
TASK-V1-03  Logging + MLflow
TASK-V1-04  Pre-commit + CI
TASK-V1-05  Makefile + template notebook
TASK-V1-06  Pipeline démo end-to-end
─── Gate V1-P0 ───
TASK-V1-07  Ingestion OHLCV ccxt
TASK-V1-08  Cleaning + alignement UTC
TASK-V1-09  Loaders unifiés
TASK-V1-10  Labels direction + triple barrier
TASK-V1-11  Audit anti-leakage
TASK-V1-12  Splits temporels
TASK-V1-13  Notebook EDA + rapport qualité
─── Gate V1-P1 ───
TASK-V1-14  Structures backtest (orders, portfolio)
TASK-V1-15  Engine event-driven
TASK-V1-16  Slippage + fees
TASK-V1-17  Métriques de performance
TASK-V1-18  Baseline Buy & Hold
TASK-V1-19  Baselines règles
TASK-V1-20  Baseline LightGBM
TASK-V1-21  Rapport HTML baselines
─── Gate V1-P2 ───
TASK-V1-22  Features momentum
TASK-V1-23  Features volatilité
TASK-V1-24  Features volume
TASK-V1-25  Feature store orchestrateur
TASK-V1-26  Dataset PyTorch fenêtré
TASK-V1-27  LSTM baseline DL
TASK-V1-28  Transformer encoder léger
─── Gate V1-P3 ───
TASK-V1-29  Walk-forward production
TASK-V1-30  Ensemble multi-seed
TASK-V1-31  Rapport final HTML
TASK-V1-32  Research report
TASK-V1-33  README + nettoyage
─── Gate V1-P4 = V1 DONE ───
```
