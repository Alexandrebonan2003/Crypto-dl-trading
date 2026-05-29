"""Root conftest.py — skip CUDA-dependent test modules when torch is unavailable.

Torch (CUDA build) requires libcudnn.so.9 at runtime; on CPU-only machines the
import fails with ``ImportError: libcudnn.so.9: cannot open shared object file``.
Rather than marking every individual test, we use pytest's ``collect_ignore``
hook here to skip collection of those modules entirely when torch cannot be
imported.  This makes ``make test`` pass on any CPU-only environment while still
allowing the GPU tests to run when torch/CUDA are fully installed.
"""
from __future__ import annotations


def _torch_importable() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except (ImportError, OSError):
        return False


# Paths are relative to the rootdir (/home/alex/Stock_project).
_CUDA_DEPENDENT_TESTS = [
    "tests/unit/models/test_ensemble.py",
    "tests/unit/models/test_lstm.py",
    "tests/unit/models/test_transformer.py",
    "tests/unit/training/test_datasets.py",
    "tests/unit/validation/test_walk_forward.py",
]

collect_ignore: list[str] = _CUDA_DEPENDENT_TESTS if not _torch_importable() else []
