"""Central path configuration — all project paths derived from REPO_ROOT."""

from pathlib import Path

from pydantic import BaseModel, model_validator


class Paths(BaseModel):
    """Central path configuration. REPO_ROOT detected dynamically at import time."""

    REPO_ROOT: Path
    DATA_RAW: Path = Path()
    DATA_PROCESSED: Path = Path()
    DATA_CACHE: Path = Path()
    MLRUNS: Path = Path()
    REPORTS: Path = Path()
    CONFIGS: Path = Path()
    LOGS: Path = Path()

    model_config = {"arbitrary_types_allowed": True}

    @model_validator(mode="after")
    def _derive_paths(self) -> "Paths":
        root = self.REPO_ROOT
        self.DATA_RAW = root / "data" / "raw"
        self.DATA_PROCESSED = root / "data" / "processed"
        self.DATA_CACHE = root / "data" / "_cache"
        self.MLRUNS = root / "mlruns"
        self.REPORTS = root / "reports"
        self.CONFIGS = root / "configs"
        self.LOGS = root / "logs"
        return self


def _find_repo_root() -> Path:
    """Walk up from this file until pyproject.toml is found."""
    candidate = Path(__file__).resolve()
    for parent in [candidate, *candidate.parents]:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path(__file__).resolve().parents[3]


PATHS = Paths(REPO_ROOT=_find_repo_root())
