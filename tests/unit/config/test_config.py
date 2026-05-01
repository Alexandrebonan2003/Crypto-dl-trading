"""Tests for src/config: paths, constants, costs, settings."""

from pathlib import Path

import pytest
import yaml

from src.config.constants import DEFAULT_SEED, HORIZON_24H, HORIZON_72H, Exchange, Symbol, Timeframe
from src.config.costs import DEFAULT_COSTS, load_costs_from_yaml
from src.config.paths import PATHS, Paths, _find_repo_root
from src.config.settings import Settings

# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------


def test_paths_repo_root_exists() -> None:
    assert PATHS.REPO_ROOT.exists()
    assert (PATHS.REPO_ROOT / "pyproject.toml").exists()


def test_paths_derived_from_root() -> None:
    assert PATHS.DATA_RAW == PATHS.REPO_ROOT / "data" / "raw"
    assert PATHS.DATA_PROCESSED == PATHS.REPO_ROOT / "data" / "processed"
    assert PATHS.DATA_CACHE == PATHS.REPO_ROOT / "data" / "_cache"
    assert PATHS.MLRUNS == PATHS.REPO_ROOT / "mlruns"
    assert PATHS.REPORTS == PATHS.REPO_ROOT / "reports"
    assert PATHS.CONFIGS == PATHS.REPO_ROOT / "configs"
    assert PATHS.LOGS == PATHS.REPO_ROOT / "logs"


def test_paths_custom_root(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").touch()
    p = Paths(REPO_ROOT=tmp_path)
    assert p.DATA_RAW == tmp_path / "data" / "raw"
    assert p.MLRUNS == tmp_path / "mlruns"


def test_find_repo_root_returns_path() -> None:
    root = _find_repo_root()
    assert isinstance(root, Path)
    assert (root / "pyproject.toml").exists()


# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------


def test_symbol_enum_iterable() -> None:
    symbols = list(Symbol)
    assert Symbol.BTC_USDT in symbols
    assert Symbol.ETH_USDT in symbols


def test_timeframe_enum_values() -> None:
    assert Timeframe.H1.value == "1h"
    assert Timeframe.H4.value == "4h"
    assert Timeframe.D1.value == "1d"


def test_exchange_enum() -> None:
    assert Exchange.BINANCE.value == "binance"


def test_constants_values() -> None:
    assert HORIZON_24H == 24
    assert HORIZON_72H == 72
    assert DEFAULT_SEED == 42


# ---------------------------------------------------------------------------
# costs
# ---------------------------------------------------------------------------


def test_costs_defaults() -> None:
    c = DEFAULT_COSTS
    assert c.taker_fee_bps == 7.5
    assert c.maker_fee_bps == 2.0
    assert c.slippage_bps_min == 2.0
    assert c.funding_rate_default == 0.0001


def test_costs_immutable() -> None:
    with pytest.raises((AttributeError, TypeError)):
        DEFAULT_COSTS.taker_fee_bps = 999.0  # type: ignore[misc]


def test_load_costs_from_yaml(tmp_path: Path) -> None:
    data = {"taker_fee_bps": 10.0, "maker_fee_bps": 3.0, "slippage_bps_min": 5.0}
    yaml_file = tmp_path / "costs.yaml"
    yaml_file.write_text(yaml.dump(data))
    costs = load_costs_from_yaml(yaml_file)
    assert costs.taker_fee_bps == 10.0
    assert costs.maker_fee_bps == 3.0
    assert costs.slippage_bps_min == 5.0
    assert costs.funding_rate_default == DEFAULT_COSTS.funding_rate_default


def test_load_costs_partial_yaml(tmp_path: Path) -> None:
    yaml_file = tmp_path / "costs.yaml"
    yaml_file.write_text(yaml.dump({"taker_fee_bps": 5.0}))
    costs = load_costs_from_yaml(yaml_file)
    assert costs.taker_fee_bps == 5.0
    assert costs.maker_fee_bps == DEFAULT_COSTS.maker_fee_bps


# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------


def test_settings_reads_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BINANCE_API_KEY", "test_key_123")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    s = Settings()
    assert s.binance_api_key == "test_key_123"
    assert s.log_level == "DEBUG"


def test_settings_defaults() -> None:
    s = Settings()
    assert s.binance_api_key == ""
    assert s.log_level == "INFO"
    assert "mlruns" in s.mlflow_tracking_uri


def test_settings_mlflow_uri_contains_path() -> None:
    s = Settings()
    assert str(PATHS.MLRUNS) in s.mlflow_tracking_uri
