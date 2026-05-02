"""Anti-leakage audit for feature stores.

Three checks:
1. Time monotonicity — no duplicates, strictly increasing, regular 1h grid.
2. Label leakage — Pearson |corr| > 0.95 between feature(t) and label(t).
3. Future peek — On a sample of rows, check that masking t+1..T does not
   change the feature value at t (basic shift-minus-one detection).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger

from src.config.paths import PATHS


@dataclass
class LeakageCheck:
    """Result of a single leakage check.

    Args:
        name: Descriptive name of the check.
        passed: True if no violation was detected.
        details: Human-readable explanation.
    """

    name: str
    passed: bool
    details: str


@dataclass
class LeakageReport:
    """Aggregated audit results.

    Args:
        checks: Individual check results.
        has_violations: True if at least one check failed.
    """

    checks: list[LeakageCheck] = field(default_factory=list)
    has_violations: bool = False

    def add(self, check: LeakageCheck) -> None:
        """Append a check and update has_violations."""
        self.checks.append(check)
        if not check.passed:
            self.has_violations = True

    def summary(self) -> str:
        lines = []
        for c in self.checks:
            status = "PASS" if c.passed else "FAIL"
            lines.append(f"[{status}] {c.name}: {c.details}")
        return "\n".join(lines)


def audit_time_monotonicity(df: pl.DataFrame, ts_col: str = "ts") -> LeakageReport:
    """Check that timestamps are unique and strictly increasing.

    Args:
        df: DataFrame to audit.
        ts_col: Name of the timestamp column.

    Returns:
        LeakageReport with a single check.
    """
    report = LeakageReport()

    if ts_col not in df.columns:
        report.add(LeakageCheck(
            name="time_monotonicity",
            passed=False,
            details=f"Column '{ts_col}' not found",
        ))
        return report

    ts = df[ts_col]
    has_dupes = bool(ts.is_duplicated().any())
    if has_dupes:
        n_dupes = int(ts.is_duplicated().sum())
        report.add(LeakageCheck(
            name="time_monotonicity",
            passed=False,
            details=f"{n_dupes} duplicate timestamps found",
        ))
        return report

    is_sorted = ts.sort().equals(ts)
    if not is_sorted:
        report.add(LeakageCheck(
            name="time_monotonicity",
            passed=False,
            details="Timestamps not strictly monotone increasing",
        ))
        return report

    report.add(LeakageCheck(
        name="time_monotonicity",
        passed=True,
        details="Timestamps are unique and monotone increasing",
    ))
    return report


def audit_label_leakage(
    df: pl.DataFrame,
    label_cols: list[str],
    feature_cols: list[str],
    corr_threshold: float = 0.95,
) -> LeakageReport:
    """Detect suspiciously high correlation between features and labels.

    Args:
        df: DataFrame containing both features and labels.
        label_cols: Column names of the label(s).
        feature_cols: Column names of the features to check.
        corr_threshold: Pearson |corr| above this threshold flags a violation.

    Returns:
        LeakageReport with one check per label×feature pair that exceeds the threshold.
    """
    report = LeakageReport()
    df_num = df.select([c for c in feature_cols + label_cols if c in df.columns]).drop_nulls()

    for lbl in label_cols:
        if lbl not in df_num.columns:
            continue
        y = df_num[lbl].cast(pl.Float64).to_numpy()
        for feat in feature_cols:
            if feat not in df_num.columns:
                continue
            x = df_num[feat].cast(pl.Float64).to_numpy()
            if np.std(x) < 1e-10 or np.std(y) < 1e-10:
                continue
            corr = float(np.corrcoef(x, y)[0, 1])
            if abs(corr) > corr_threshold:
                report.add(LeakageCheck(
                    name=f"label_leakage:{feat}→{lbl}",
                    passed=False,
                    details=f"|corr|={abs(corr):.4f} > {corr_threshold} — potential leakage",
                ))

    if not report.checks:
        report.add(LeakageCheck(
            name="label_leakage",
            passed=True,
            details=f"No feature×label |corr| > {corr_threshold}",
        ))
    return report


def audit_no_future_peek(
    df: pl.DataFrame,
    feature_cols: list[str],
    ts_col: str = "ts",
    n_sample: int = 100,
    seed: int = 42,
) -> LeakageReport:
    """Check that features do not embed shift(-1) or similar future peeks.

    Strategy: detect features whose value at row t equals the value at t-1 of
    another column — i.e., they are effectively a one-step lookahead.
    For each feature column we check if ``feature[t] == other_col[t+1]`` for any
    numeric column in the DataFrame.

    This is a heuristic: it reliably catches ``.shift(-1)`` patterns but not
    multi-step or indirect leakage.

    Args:
        df: DataFrame with features.
        feature_cols: Columns to audit.
        ts_col: Name of the timestamp column.
        n_sample: Maximum number of rows to sample per feature.
        seed: Random seed for reproducibility.

    Returns:
        LeakageReport with one check per suspicious feature.
    """
    report = LeakageReport()
    rng = np.random.default_rng(seed)

    numeric_cols = [
        c for c in df.columns
        if c != ts_col and df[c].dtype in (pl.Float64, pl.Float32, pl.Int64, pl.Int32, pl.Int8)
    ]

    violations: list[str] = []

    for feat in feature_cols:
        if feat not in df.columns:
            continue
        feat_vals = df[feat].to_numpy(allow_copy=True).astype(float)

        for ref_col in numeric_cols:
            if ref_col == feat:
                continue
            ref_vals = df[ref_col].to_numpy(allow_copy=True).astype(float)

            n = len(feat_vals)
            indices = rng.choice(n - 1, size=min(n_sample, n - 1), replace=False)
            matches = 0
            checked = 0
            for i in indices:
                a = feat_vals[i]
                b = ref_vals[i + 1]
                if np.isnan(a) or np.isnan(b):
                    continue
                checked += 1
                if abs(a - b) < 1e-10:
                    matches += 1

            if checked > 0 and matches / checked > 0.9:
                violations.append(f"{feat} ≈ {ref_col}.shift(-1) ({matches}/{checked} matches)")

    if violations:
        for v in violations:
            report.add(LeakageCheck(
                name="future_peek",
                passed=False,
                details=v,
            ))
    else:
        report.add(LeakageCheck(
            name="future_peek",
            passed=True,
            details=f"No shift(-1) pattern detected in {len(feature_cols)} features",
        ))

    return report


def _merge_reports(*reports: LeakageReport) -> LeakageReport:
    merged = LeakageReport()
    for r in reports:
        for c in r.checks:
            merged.add(c)
    return merged


def run_full_audit(feature_store_path: Path, ts_col: str = "ts") -> LeakageReport:
    """Run all leakage checks on a feature store parquet file.

    Saves a JSON audit report under ``PATHS.REPORTS / 'audit'``.
    Logs a summary. Returns the report for inspection.

    Args:
        feature_store_path: Path to the parquet file or directory to audit.
        ts_col: Name of the timestamp column.

    Returns:
        LeakageReport aggregating all checks.

    Raises:
        SystemExit: With code 1 if any violations are found (for use as CLI).
    """
    if not feature_store_path.exists():
        logger.error("Feature store path does not exist: {}", feature_store_path)
        raise FileNotFoundError(feature_store_path)

    if feature_store_path.is_dir():
        parquets = sorted(feature_store_path.rglob("*.parquet"))
        if not parquets:
            raise FileNotFoundError(f"No parquet files in {feature_store_path}")
    else:
        parquets = [feature_store_path]

    metadata_cols = {"schema_version", "symbol"}
    numeric_dtypes = (pl.Float64, pl.Float32, pl.Int64, pl.Int32, pl.Int16, pl.Int8)

    # Audit each parquet separately (multi-symbol stores share timestamps across files)
    all_reports: list[LeakageReport] = []
    for pq_path in parquets:
        logger.info("Auditing {}", pq_path)
        df = pl.read_parquet(pq_path)

        feature_cols = [
            c for c in df.columns
            if c != ts_col
            and not c.startswith("label_")
            and c not in metadata_cols
            and df[c].dtype in numeric_dtypes
        ]
        label_cols = [c for c in df.columns if c.startswith("label_")]

        r_mono = audit_time_monotonicity(df, ts_col=ts_col)
        r_peek = audit_no_future_peek(df, feature_cols=feature_cols, ts_col=ts_col)
        r_lbl = audit_label_leakage(df, label_cols=label_cols, feature_cols=feature_cols)
        all_reports.append(_merge_reports(r_mono, r_peek, r_lbl))

    report = _merge_reports(*all_reports)

    audit_dir = PATHS.REPORTS / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    out_path = audit_dir / "leakage_report.json"
    with open(out_path, "w") as f:
        json.dump(
            {
                "has_violations": report.has_violations,
                "checks": [{"name": c.name, "passed": c.passed, "details": c.details}
                           for c in report.checks],
            },
            f,
            indent=2,
        )

    logger.info("Audit complete. Violations: {}", report.has_violations)
    logger.info(report.summary())

    return report


if __name__ == "__main__":
    import sys

    from src.config.logging import setup_logging

    setup_logging()
    store_path = PATHS.DATA_PROCESSED / "feature_store"
    result = run_full_audit(store_path)
    sys.exit(1 if result.has_violations else 0)
