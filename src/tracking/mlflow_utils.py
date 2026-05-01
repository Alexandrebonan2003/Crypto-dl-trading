"""MLflow run helpers."""

import platform
import socket
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager

import mlflow
from loguru import logger

from src.config.constants import DEFAULT_SEED
from src.config.settings import Settings


def _git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.stdout.strip() if result.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


@contextmanager
def mlflow_run(
    experiment_name: str,
    run_name: str | None = None,
    tags: dict[str, str] | None = None,
) -> Iterator[mlflow.ActiveRun]:
    """Create or reuse an MLflow experiment and start a run.

    Sets the tracking URI from Settings, tags the run with seed, git SHA and
    hostname, then yields the active run.

    Args:
        experiment_name: Name of the MLflow experiment.
        run_name: Optional display name for the run.
        tags: Additional tags to attach to the run.

    Yields:
        The active MLflow run.
    """
    settings = Settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(experiment_name)

    base_tags: dict[str, str] = {
        "seed": str(DEFAULT_SEED),
        "git_sha": _git_sha(),
        "hostname": socket.gethostname(),
        "python_platform": platform.python_version(),
    }
    if tags:
        base_tags.update(tags)

    logger.info("Starting MLflow run: experiment={} run_name={}", experiment_name, run_name)
    with mlflow.start_run(run_name=run_name, tags=base_tags) as run:
        yield run
    logger.info("MLflow run {} finished", run.info.run_id)


def log_dict_as_params(params: dict, prefix: str = "") -> None:
    """Flatten a nested dict and log via mlflow.log_params.

    Args:
        params: Flat or nested dictionary of parameters.
        prefix: Key prefix added to every flattened key.
    """
    flat: dict[str, str] = {}

    def _flatten(d: dict, parent: str) -> None:
        for k, v in d.items():
            key = f"{parent}.{k}" if parent else k
            if isinstance(v, dict):
                _flatten(v, key)
            else:
                flat[key] = str(v)

    _flatten(params, prefix)
    mlflow.log_params(flat)
