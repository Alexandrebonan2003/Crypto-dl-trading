"""Train Temporal Transformer direction classifier on V1 feature store.

Trains a binary direction classifier (up vs down) on BTC/USDT hourly features.
Saves: checkpoint, scaler, metadata JSON, and test-set predictions parquet.

Usage:
    uv run python scripts/train_transformer.py
    uv run python scripts/train_transformer.py --symbol BTC/USDT --epochs 20
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader

try:
    import lightning as pl_lightning
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
except ImportError:
    import pytorch_lightning as pl_lightning  # type: ignore[no-redef]
    from pytorch_lightning.callbacks import (  # type: ignore[no-redef]
        EarlyStopping,
        ModelCheckpoint,
    )

try:
    from torchmetrics.functional.classification import (
        multiclass_accuracy,
        multiclass_auroc,
        multiclass_f1_score,
    )
except ImportError:
    from torchmetrics.functional import (  # type: ignore[no-redef]
        multiclass_accuracy,
        multiclass_auroc,
        multiclass_f1_score,
    )

import mlflow

from src.config.constants import DEFAULT_SEED, HORIZON_24H
from src.config.logging import setup_logging
from src.config.paths import PATHS
from src.labels.direction import label_direction
from src.models.transformer.model import TemporalTransformer
from src.tracking.mlflow_utils import log_dict_as_params, mlflow_run
from src.training.datasets import TemporalScaler, WindowedTimeSeriesDataset
from src.validation.splits import simple_chronological_split, split_dataframe

setup_logging()

N_CLASSES = 2
WINDOW_SIZE = 48
BATCH_SIZE = 128
MAX_EPOCHS = 20
PATIENCE = 5

_NON_FEATURE_COLS = frozenset(
    {"ts", "symbol", "schema_version", "open", "high", "low", "close", "volume"}
)
_LABEL_PREFIXES = ("label_", "fwd_")
_NUMERIC_DTYPES = {pl.Float64, pl.Float32, pl.Int8, pl.Int16, pl.Int32, pl.Int64}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Transformer direction classifier")
    p.add_argument("--symbol", default="BTC/USDT")
    p.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    p.add_argument("--batch", type=int, default=BATCH_SIZE)
    p.add_argument("--window", type=int, default=WINDOW_SIZE)
    p.add_argument("--patience", type=int, default=PATIENCE)
    return p.parse_args()


def get_feature_cols(df: pl.DataFrame) -> list[str]:
    """Return numeric feature columns from the feature store."""
    return [
        c for c in df.columns
        if c not in _NON_FEATURE_COLS
        and not any(c.startswith(p) for p in _LABEL_PREFIXES)
        and df.schema[c] in _NUMERIC_DTYPES
    ]


def main() -> None:
    args = parse_args()
    torch.manual_seed(DEFAULT_SEED)
    np.random.seed(DEFAULT_SEED)

    sym_key = args.symbol.replace("/", "_")
    parquet = PATHS.DATA_PROCESSED / "feature_store" / f"symbol={sym_key}" / "features.parquet"

    if not parquet.exists():
        raise FileNotFoundError(
            f"Feature store not found: {parquet}. Run 'make features' first."
        )

    # ── Load features + labels ──────────────────────────────────────────
    df = pl.read_parquet(parquet)
    df = label_direction(df, horizon_bars=HORIZON_24H, threshold_up=0.0)

    label_col_raw = f"label_dir_h{HORIZON_24H}"
    valid_col = f"label_is_valid_h{HORIZON_24H}"

    # Binary label: +1 → 1 (up), everything else → 0 (down/flat)
    bin_label = "label_binary"
    df = df.with_columns(
        pl.when(pl.col(label_col_raw) == 1).then(1).otherwise(0).cast(pl.Int64).alias(bin_label)
    )

    df_valid = df.filter(pl.col(valid_col) == True)  # noqa: E712

    feature_cols = get_feature_cols(df_valid)
    n_features = len(feature_cols)
    print(f"Symbol: {args.symbol} | Rows: {len(df_valid)} | Features: {n_features}")

    # ── Chronological split 70/15/15 ────────────────────────────────────
    split = simple_chronological_split(df_valid, train_pct=0.7, val_pct=0.15)
    df_train, df_val, df_test = split_dataframe(df_valid, split)

    print(
        f"Split: train={len(df_train)} val={len(df_val)} test={len(df_test)}"
        f"  ({split.test_start.date()} → {split.test_end.date()})"
    )

    # ── Scaler: fit on train only ────────────────────────────────────────
    scaler = TemporalScaler()
    scaler.fit(df_train, feature_cols)

    # ── Datasets + DataLoaders ───────────────────────────────────────────
    train_ds = WindowedTimeSeriesDataset(
        df_train, feature_cols, bin_label, args.window, scaler=scaler
    )
    val_ds = WindowedTimeSeriesDataset(
        df_val, feature_cols, bin_label, args.window, scaler=scaler
    )
    test_ds = WindowedTimeSeriesDataset(
        df_test, feature_cols, bin_label, args.window, scaler=scaler
    )

    train_dl = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True, num_workers=0, pin_memory=True
    )
    val_dl = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)
    test_dl = DataLoader(test_ds, batch_size=args.batch, shuffle=False, num_workers=0)

    print(
        f"Dataset sizes: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}"
    )

    # ── Model ────────────────────────────────────────────────────────────
    model = TemporalTransformer(
        n_features=n_features,
        n_classes=N_CLASSES,
        d_model=128,
        n_heads=4,
        n_layers=4,
        d_ff=256,
        dropout=0.1,
        lr=1e-4,
        warmup_steps=200,
    )

    # ── Checkpoint & Early Stopping ──────────────────────────────────────
    ckpt_dir = PATHS.DATA_PROCESSED / "models" / "transformer"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    ckpt_cb = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        filename=f"{sym_key}_best",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
    )
    early_stop_cb = EarlyStopping(monitor="val_loss", patience=args.patience, mode="min")

    trainer = pl_lightning.Trainer(
        max_epochs=args.epochs,
        callbacks=[ckpt_cb, early_stop_cb],
        enable_progress_bar=True,
        log_every_n_steps=20,
        accelerator="auto",
        devices=1,
    )

    # ── Training ─────────────────────────────────────────────────────────
    t0 = time.time()
    with mlflow_run(
        experiment_name="V1_dl_training", run_name=f"transformer_{sym_key}"
    ) as run:
        log_dict_as_params(
            {
                "model": "Transformer",
                "symbol": args.symbol,
                "n_features": n_features,
                "n_classes": N_CLASSES,
                "d_model": 128,
                "n_heads": 4,
                "n_layers": 4,
                "d_ff": 256,
                "dropout": 0.1,
                "window_size": args.window,
                "batch_size": args.batch,
                "max_epochs": args.epochs,
                "patience": args.patience,
            }
        )

        trainer.fit(model, train_dl, val_dl)
        elapsed = time.time() - t0

        # ── Test inference ────────────────────────────────────────────────
        best_ckpt = ckpt_cb.best_model_path
        if best_ckpt:
            best_model = TemporalTransformer.load_from_checkpoint(
                best_ckpt,
                n_features=n_features,
                n_classes=N_CLASSES,
            )
        else:
            best_model = model

        best_model.eval()
        best_model = best_model.to("cpu")

        all_preds: list[torch.Tensor] = []
        all_probs: list[torch.Tensor] = []
        all_labels: list[torch.Tensor] = []

        with torch.no_grad():
            for x_batch, y_batch in test_dl:
                logits = best_model(x_batch.to("cpu"))
                probs = logits.softmax(dim=-1)
                preds = logits.argmax(dim=-1)
                all_preds.append(preds)
                all_probs.append(probs)
                all_labels.append(y_batch)

        preds_t = torch.cat(all_preds)
        probs_t = torch.cat(all_probs)
        labels_t = torch.cat(all_labels)

        test_acc = multiclass_accuracy(preds_t, labels_t, num_classes=N_CLASSES).item()
        test_auc = multiclass_auroc(probs_t, labels_t, num_classes=N_CLASSES).item()
        test_f1 = multiclass_f1_score(
            preds_t, labels_t, num_classes=N_CLASSES, average="macro"
        ).item()

        mlflow.log_metrics(
            {
                "test_accuracy": test_acc,
                "test_auc": test_auc,
                "test_f1_macro": test_f1,
                "elapsed_sec": elapsed,
                "stopped_epoch": trainer.current_epoch,
            }
        )

        print(f"\n{'='*55}")
        print(f"Transformer — {args.symbol}")
        print(f"{'='*55}")
        print(f"  Elapsed:      {elapsed:.0f}s ({elapsed/60:.1f} min)")
        print(f"  Stopped epoch:{trainer.current_epoch}")
        print(f"  Test Acc:     {test_acc:.4f}")
        print(f"  Test AUC:     {test_auc:.4f}")
        print(f"  Test F1 mac:  {test_f1:.4f}")
        print(f"{'='*55}")

        # ── Save predictions parquet for backtest ─────────────────────────
        ts_vals = df_test["ts"].to_list()
        ts_for_windows = [ts_vals[i + args.window - 1] for i in range(len(test_ds))]
        prob_up_list = probs_t[:, 1].tolist()

        pred_df = pl.DataFrame(
            {
                "ts": ts_for_windows,
                "prob_up": prob_up_list,
            }
        )
        pred_path = ckpt_dir / f"{sym_key}_predictions.parquet"
        pred_df.write_parquet(pred_path)

        # ── Save scaler ───────────────────────────────────────────────────
        scaler_path = ckpt_dir / f"{sym_key}_scaler.json"
        scaler.save(scaler_path)

        # ── Save metadata ─────────────────────────────────────────────────
        meta = {
            "symbol": args.symbol,
            "model": "Transformer",
            "n_features": n_features,
            "n_classes": N_CLASSES,
            "d_model": 128,
            "n_heads": 4,
            "n_layers": 4,
            "d_ff": 256,
            "window_size": args.window,
            "feature_cols": feature_cols,
            "test_start": str(split.test_start.date()),
            "test_end": str(split.test_end.date()),
            "test_acc": test_acc,
            "test_auc": test_auc,
            "test_f1": test_f1,
            "elapsed_sec": elapsed,
            "stopped_epoch": trainer.current_epoch,
            "checkpoint": best_ckpt,
            "predictions_parquet": str(pred_path),
            "mlflow_run_id": run.info.run_id,
        }
        meta_path = ckpt_dir / f"{sym_key}_meta.json"
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

        print(f"\nSaved: {pred_path}")
        print(f"Saved: {meta_path}")


if __name__ == "__main__":
    main()
