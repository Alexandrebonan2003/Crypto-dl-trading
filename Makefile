.DEFAULT_GOAL := help

.PHONY: help install lint format type test test-cov clean dataset-demo dataset audit features report-baselines report-final train-lstm train-transformer fetch-funding report-v1-5 report-v2-p0 fetch-derivatives fetch-macro resample-d1 dataset-v2 backtest-cross-sectional report-v2-p3b backtest-funding-carry report-v2-p3c dashboard report-v2-p7 monitor paper-reset

help: ## Show available commands
	@grep -E '^[a-zA-Z_-]+:.*##' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*##"}; {printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}'

install: ## Install all dependencies via uv
	uv sync --all-groups

lint: ## Run ruff check on src/ and tests/
	uv run ruff check src/ tests/

format: ## Run ruff format on src/ and tests/
	uv run ruff format src/ tests/

type: ## Run mypy on src/
	uv run mypy src/

test: ## Run pytest (unit tests)
	uv run pytest tests/unit/ -q

test-cov: ## Run pytest with coverage report
	uv run pytest --cov=src --cov-report=term-missing --cov-fail-under=80 -q

clean: ## Remove caches and build artifacts
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .mypy_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .ruff_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name htmlcov -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true

dataset-demo: ## Fetch 1 month of BTC/USDT H1 demo data (parquet)
	uv run python scripts/fetch_ohlcv.py --symbol BTC/USDT --timeframe 1h --since 30d --exchange binance

dataset: ## Fetch 4+ years BTC+ETH H1 data (full pipeline)
	uv run python scripts/fetch_ohlcv.py --symbol BTC/USDT,ETH/USDT --timeframe 1h --since 2021-01-01 --exchange binance

audit: ## Run anti-leakage audit on feature store
	uv run python -m src.features.audit

features: ## Build feature store (all symbols, all families)
	uv run python scripts/build_features.py

report-baselines: ## Generate baselines comparison HTML report
	uv run python scripts/generate_baseline_report.py

report-final: ## Generate final V1 HTML report
	uv run python scripts/generate_final_report.py

train-lstm: ## Train LSTM direction classifier on BTC/USDT feature store (requires GPU)
	uv run python scripts/train_lstm.py --symbol BTC/USDT

train-transformer: ## Train Transformer direction classifier on BTC/USDT feature store (requires GPU)
	uv run python scripts/train_transformer.py --symbol BTC/USDT

fetch-funding: ## Fetch BTC+ETH funding rate history from Binance futures (public)
	uv run python scripts/fetch_funding.py

report-v1-5: ## Generate V1.5 HTML report (calibration, thresholds, vol sizing, funding)
	uv run python scripts/generate_v1_5_report.py

report-v2-p0: ## Generate V2-P0 D1 baselines HTML report
	uv run python scripts/generate_v2_p0_report.py

fetch-derivatives: ## Fetch OI + LSR from Binance fapi for V2 assets
	uv run python scripts/fetch_derivatives.py

fetch-macro: ## Fetch DXY, TNX, VIX via yfinance
	uv run python scripts/fetch_macro.py

resample-d1: ## Resample H1 OHLCV to D1 in data/processed/ohlcv_d1/
	uv run python scripts/resample_to_d1.py

backtest-cross-sectional: ## Run V2-P3b cross-sectional momentum walk-forward backtest
	uv run python scripts/backtest_cross_sectional.py

report-v2-p3b: ## Generate V2-P3b cross-sectional momentum HTML report
	uv run python scripts/generate_v2_p3b_report.py

backtest-funding-carry: ## Run V2-P3c funding carry walk-forward backtest (BTC+ETH)
	uv run python scripts/backtest_funding_carry.py

report-v2-p3c: ## Generate V2-P3c funding carry HTML report
	uv run python scripts/generate_v2_p3c_report.py

dashboard: ## Launch Streamlit monitoring dashboard (port 8501)
	streamlit run scripts/run_dashboard.py

report-v2-p7: ## Generate V2-P7 monitoring infrastructure HTML report
	uv run python scripts/generate_v2_p7_report.py

monitor: ## Run V2-P7.1 daily monitoring checks and print status report
	uv run python scripts/run_monitoring.py

paper-reset: ## Archive data/paper/ → data/paper_archive/TIMESTAMP/ and reset (prompts for confirmation)
	uv run python scripts/paper_reset.py

dataset-v2: ## Full V2 dataset pipeline (5 assets + derivatives + macro + D1 resample)
	uv run python scripts/fetch_ohlcv.py --symbol BTC/USDT,ETH/USDT,SOL/USDT,BNB/USDT,AVAX/USDT --timeframe 1h --since 2021-01-01 --exchange binance
	uv run python scripts/resample_to_d1.py
	uv run python scripts/fetch_derivatives.py
	uv run python scripts/fetch_macro.py
