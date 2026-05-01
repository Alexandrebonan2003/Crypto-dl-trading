# CHANGELOG

## [TASK-V1-01] — Initialisation du repo et de l'environnement uv

### Fichiers créés
- `pyproject.toml` — configuration projet, dépendances (core + ml + dl + dev), ruff, mypy, pytest
- `.python-version` — Python 3.11
- `.gitignore` — Python standard + data/, mlruns/, logs/, .env, htmlcov/
- `README.md` — Quickstart minimal
- `uv.lock` — généré par uv sync
- `src/` — arborescence complète avec `__init__.py` pour tous les packages
- `tests/` — arborescence complète avec `__init__.py`, `conftest.py`
- `data/raw/`, `data/processed/ohlcv/`, `data/processed/feature_store/`, `data/_cache/` — dossiers gitignored avec `.gitkeep`
- `configs/datasets/`, `configs/models/`, `configs/backtests/` — dossiers placeholder
- `notebooks/`, `reports/`, `scripts/` — dossiers placeholder

### Commandes exécutées
```bash
uv sync --all-groups
uv run python -c "import polars, torch, lightgbm, mlflow; print('OK')"
```

### Résultat des validations
- `uv sync --all-groups` : OK
- `import polars, torch, lightgbm, mlflow` : OK

### Prochaine tâche
TASK-V1-02 — Configuration centralisée (`src/config/paths.py`, `constants.py`, `costs.py`, `settings.py`)

---

## [TASK-V1-02] — Configuration centralisée

### Fichiers créés
- `src/config/paths.py` — `Paths` (Pydantic BaseModel), `PATHS` singleton, `_find_repo_root()`
- `src/config/constants.py` — `Symbol`, `Timeframe`, `Exchange` (StrEnum), `HORIZON_24H`, `HORIZON_72H`, `DEFAULT_SEED`
- `src/config/costs.py` — `TradingCosts` (frozen dataclass), `DEFAULT_COSTS`, `load_costs_from_yaml()`
- `src/config/settings.py` — `Settings` (pydantic-settings BaseSettings, lit `.env`)
- `tests/unit/config/test_config.py` — 15 tests couvrant paths, enums, costs, settings

### Commandes exécutées
```bash
uv add --group dev types-PyYAML   # stubs mypy manquants
uv run ruff check src/config/ tests/unit/config/
uv run mypy src/config/
uv run pytest tests/unit/config/ -v
```

### Résultat des validations
- `ruff check` : 0 erreur
- `mypy src/config/` : Success, no issues in 5 source files
- `pytest tests/unit/config/` : 15/15 passed

### Décisions techniques
- Enums migrés vers `StrEnum` (Python 3.11, recommandation ruff UP042)
- `Paths` utilise un `model_validator` pour dériver tous les sous-chemins depuis `REPO_ROOT`
- `Settings.mlflow_tracking_uri` utilise `default_factory` pour référencer `PATHS.MLRUNS` à l'instanciation

---

## [TASK-V1-03] — Logging structuré et utilitaires MLflow

### Fichiers créés
- `src/config/logging.py` — `setup_logging()` : stdout colorisé + fichier rotatif loguru dans `PATHS.LOGS`
- `src/tracking/mlflow_utils.py` — `mlflow_run()` (context manager), `log_dict_as_params()` (flatten nested dict)
- `tests/unit/tracking/test_mlflow_utils.py` — 5 tests (logging, run tags, params, nested dict, prefix)

### Commandes exécutées
```bash
uv run pytest tests/unit/tracking/ -v
uv run ruff check src/config/logging.py src/tracking/mlflow_utils.py
uv run mypy src/config/logging.py src/tracking/mlflow_utils.py
```

### Résultat des validations
- `ruff check` : 0 erreur
- `mypy` : Success, no issues in 2 source files
- `pytest tests/unit/tracking/` : 5/5 passed

---

## [TASK-V1-04] — Pre-commit + CI GitHub Actions

### Fichiers créés
- `.pre-commit-config.yaml` — hooks : check-yaml, end-of-file-fixer, trailing-whitespace, ruff, ruff-format, mypy, pytest-unit
- `.github/workflows/ci.yml` — CI sur push/PR main : uv install → ruff → mypy → pytest --cov ≥ 80%

### Commandes exécutées
```bash
uv run python -c "import yaml; [yaml.safe_load(open(f)) for f in ['.pre-commit-config.yaml', '.github/workflows/ci.yml']]"
```

### Résultat des validations
- YAML syntaxiquement valides : OK
- Pas de git repo local → `pre-commit install` non exécuté (sera actif après `git init`)

---

## [TASK-V1-05] — Makefile et template notebook

### Fichiers créés
- `Makefile` — cibles : help, install, lint, format, type, test, test-cov, clean, dataset-demo, audit, features, report-baselines, report-final
- `notebooks/_template.ipynb` — 4 cellules (titre/date/objectif, imports+seed+logging, data loading, analysis)

### Commandes exécutées
```bash
make help
make test
```

### Résultat des validations
- `make help` : toutes les cibles affichées OK
- `make test` : 20/20 passed

---

## [TASK-V1-06] — Pipeline démo end-to-end

### Fichiers créés
- `scripts/fetch_ohlcv.py` — CLI argparse : --symbol, --timeframe, --since, --exchange ; pagination ccxt + retry tenacity ; sauvegarde parquet sous `data/raw/`
- `scripts/demo_buyhold.py` — lit parquet, calcule equity + max_drawdown, sauve PNG, logge MLflow (experiment `V1_demo`)
- `notebooks/V1_demo_buyhold.ipynb` — version interactive du démo
- `tests/unit/scripts/test_equity_calc.py` — 7 tests sur `compute_equity` et `compute_max_drawdown` (fonctions pures)
- `pyproject.toml` — ajout override mypy `ccxt` (ignore_missing_imports)

### Commandes exécutées
```bash
make dataset-demo        # 720 bars BTC/USDT H1 → data/raw/binance/BTC_USDT/1h.parquet
uv run python scripts/demo_buyhold.py  # → reports/V1_demo_buyhold.png + run MLflow
uv run pytest tests/unit/scripts/ -v  # 7/7 passed
make lint && make type && make test    # 0 erreur ruff, 0 erreur mypy, 27/27 tests
```

### Résultat des validations
- `make dataset-demo` : 720 bars téléchargés et écrits en parquet ✓
- `demo_buyhold.py` : PNG généré (196 KB), run MLflow loggé ✓
- `make lint` : 0 erreur ✓
- `make type` : 0 erreur (21 fichiers src/) ✓
- `make test` : 27/27 passed ✓

### Résultat démo
- BTC/USDT H1 — 30 jours (2026-04-01 → 2026-05-01)
- Total return : +14.9%
- Max drawdown : -5.2%

---

## ✅ GATE V1-P0 VALIDÉE

| Critère | Statut |
|---------|--------|
| `uv sync && uv run pytest` passe en < 5 min | ✓ 27 tests, ~2s |
| CI GitHub Actions définie sur `main` | ✓ `.github/workflows/ci.yml` |
| `make dataset-demo` produit un parquet BTC H1 1 mois | ✓ 720 bars |
| `scripts/demo_buyhold.py` produit PNG + run MLflow | ✓ |
| Pre-commit hooks définis | ✓ `.pre-commit-config.yaml` |

### Prochaine tâche
TASK-V1-07 — Ingestion OHLCV multi-actif via ccxt (`src/data/ingestion/ccxt_ohlcv.py`, `src/data/exceptions.py`, tests)
