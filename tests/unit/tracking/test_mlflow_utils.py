"""Tests for src/tracking/mlflow_utils and src/config/logging."""

from pathlib import Path

import mlflow
import pytest

from src.config.logging import setup_logging
from src.tracking.mlflow_utils import log_dict_as_params, mlflow_run


def test_setup_logging_creates_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.config.paths as paths_mod

    original = paths_mod.PATHS.LOGS
    monkeypatch.setattr(paths_mod.PATHS, "LOGS", tmp_path / "logs")
    try:
        setup_logging(level="DEBUG")
        assert (tmp_path / "logs").exists()
    finally:
        monkeypatch.setattr(paths_mod.PATHS, "LOGS", original)


def test_mlflow_run_logs_params(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file://{tmp_path / 'mlruns'}")
    mlflow.set_tracking_uri(f"file://{tmp_path / 'mlruns'}")

    with mlflow_run("test_experiment", run_name="test_run") as run:
        log_dict_as_params({"lr": 0.001, "epochs": 10})
        run_id = run.info.run_id

    client = mlflow.tracking.MlflowClient(tracking_uri=f"file://{tmp_path / 'mlruns'}")
    run_data = client.get_run(run_id)
    assert run_data.data.params["lr"] == "0.001"
    assert run_data.data.params["epochs"] == "10"


def test_mlflow_run_sets_tags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file://{tmp_path / 'mlruns'}")
    mlflow.set_tracking_uri(f"file://{tmp_path / 'mlruns'}")

    with mlflow_run("tag_test", tags={"custom_tag": "abc"}) as run:
        run_id = run.info.run_id

    client = mlflow.tracking.MlflowClient(tracking_uri=f"file://{tmp_path / 'mlruns'}")
    run_data = client.get_run(run_id)
    assert run_data.data.tags.get("custom_tag") == "abc"
    assert "seed" in run_data.data.tags
    assert "git_sha" in run_data.data.tags


def test_log_dict_as_params_nested(tmp_path: Path) -> None:
    tracking_uri = f"file://{tmp_path / 'mlruns'}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("nested_test")

    with mlflow.start_run() as run:
        log_dict_as_params({"model": {"lr": 0.01, "layers": 3}, "data": {"window": 64}})
        run_id = run.info.run_id

    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    logged = client.get_run(run_id).data.params
    assert logged["model.lr"] == "0.01"
    assert logged["model.layers"] == "3"
    assert logged["data.window"] == "64"


def test_log_dict_as_params_with_prefix(tmp_path: Path) -> None:
    tracking_uri = f"file://{tmp_path / 'mlruns'}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("prefix_test")

    with mlflow.start_run() as run:
        log_dict_as_params({"lr": 1e-3}, prefix="lstm")
        run_id = run.info.run_id

    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    logged = client.get_run(run_id).data.params
    assert logged["lstm.lr"] == "0.001"
