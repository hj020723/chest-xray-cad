#!/usr/bin/env python3
"""Train patient-disjoint NIH folds and select checkpoints by validation AUROC."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from cxr_cad.constants import DISEASES
from cxr_cad.data.manifests import CLAHE_IMAGE_DIR, IMAGE_DIR, METADATA_CSV, SPLIT_DIR, TEST_LIST
from cxr_cad.evaluation.metrics import compute_multilabel_metrics
from cxr_cad.paths import ROOT
from cxr_cad.training import engine, split_validation
from cxr_cad.training.config import (
    add_training_arguments,
    load_config,
    training_settings,
    validate_run_tag,
)
from cxr_cad.training.engine import calculate_pos_weight, select_device, set_seed
from cxr_cad.training.losses import FocalLossWithLogits
from cxr_cad.training.split_validation import verify_patient_split

CHECKPOINT_ROOT = ROOT / "checkpoints" / "training"
LOG_ROOT = ROOT / "logs" / "training"
REPORT_ROOT = ROOT / "reports" / "training"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CXR14 5-fold training")
    add_training_arguments(parser)
    parser.add_argument("--gamma", required=True, type=float, choices=[0.0, 1.0, 2.0])
    parser.add_argument("--folds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument(
        "--run-tag",
        type=str,
        default="cv",
        help="Output namespace, e.g. 'smoke' for a test run or 'cv' for final CV",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--clahe", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=0,
        help="Debug only: limit train batches per epoch; 0 means no limit",
    )
    parser.add_argument(
        "--max-val-batches",
        type=int,
        default=0,
        help="Debug only: limit validation batches; 0 means no limit",
    )
    return parser.parse_args()


def resolve_settings(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    return training_settings(args, config, final=False)


def verify_official_test_patient_separation(cv_df: pd.DataFrame) -> None:
    split_validation.verify_test_patient_separation(cv_df, METADATA_CSV, TEST_LIST)


def make_loader(
    csv_path: Path,
    settings: dict[str, Any],
    shuffle: bool,
) -> DataLoader:
    selected_image_dir = CLAHE_IMAGE_DIR if bool(settings["use_clahe"]) else IMAGE_DIR
    if not selected_image_dir.is_dir():
        raise FileNotFoundError(
            f"Image directory not found: {selected_image_dir}. "
            "For CLAHE runs, run python -m cxr_cad.data.precompute_clahe first."
        )

    return engine.make_loader(csv_path, selected_image_dir, settings, shuffle=shuffle)


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: FocalLossWithLogits,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    max_batches: int = 0,
) -> float:
    loss, _ = engine.train_one_epoch(
        model, loader, criterion, optimizer, scaler, device, use_amp, max_batches
    )
    return loss


@torch.inference_mode()
def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: FocalLossWithLogits,
    device: torch.device,
    use_amp: bool,
    ece_bins: int,
    max_batches: int = 0,
) -> tuple[float, dict[str, float], list[dict[str, float | str | int]]]:
    """Return mean loss, aggregate metrics, and per-disease metrics for the fold."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    target_batches: list[np.ndarray] = []
    probability_batches: list[np.ndarray] = []

    for batch_index, (images, labels) in enumerate(loader):
        if max_batches > 0 and batch_index >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with engine.autocast_context(use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        probabilities = torch.sigmoid(logits.float())
        batch_size = images.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size
        target_batches.append(labels.cpu().numpy())
        probability_batches.append(probabilities.cpu().numpy())

    if total_samples == 0:
        raise RuntimeError("No validation batches were processed")

    y_true = np.concatenate(target_batches, axis=0)
    y_prob = np.concatenate(probability_batches, axis=0)
    summary, per_class = compute_multilabel_metrics(
        y_true,
        y_prob,
        DISEASES,
        n_bins=ece_bins,
    )
    return total_loss / total_samples, summary, per_class


def update_fold_reports(
    metrics_dir: Path,
    fold_row: dict[str, Any],
    class_rows: list[dict[str, Any]],
    fold: int,
    run_tag: str,
) -> None:
    """Replace results for one fold and recompute summaries for the current run tag."""
    metrics_dir.mkdir(parents=True, exist_ok=True)
    fold_path = metrics_dir / "fold_metrics.csv"
    class_path = metrics_dir / "per_class_metrics.csv"

    for path, rows, sort_columns in (
        (fold_path, [fold_row], ["Fold"]),
        (class_path, class_rows, ["Fold", "Disease"]),
    ):
        updated = pd.DataFrame(rows)
        if path.exists():
            previous = pd.read_csv(path)
            updated = pd.concat([previous[previous["Fold"] != fold], updated], ignore_index=True)
        updated.sort_values(sort_columns).to_csv(path, index=False)

    metric_df = pd.read_csv(fold_path)
    summary_row = {
        "Model": fold_row["Model"],
        "Gamma": fold_row["Gamma"],
        "Completed_Folds": int(metric_df["Fold"].nunique()),
    }
    for metric in ("Best_Val_AUROC", "Best_Val_AUPRC", "Best_Val_ECE"):
        values = pd.to_numeric(metric_df[metric], errors="coerce").dropna()
        summary_row[f"Mean_{metric.replace('Best_Val_', '')}"] = (
            float(values.mean()) if len(values) else math.nan
        )
        summary_row[f"Std_{metric.replace('Best_Val_', '')}"] = (
            float(values.std(ddof=1)) if len(values) > 1 else 0.0 if len(values) == 1 else math.nan
        )
    pd.DataFrame([summary_row]).to_csv(metrics_dir / "cv_summary.csv", index=False)

    # Compare only matching run tags to keep smoke tests separate.
    model_dir = REPORT_ROOT / fold_row["Model"]
    comparison_rows = []
    for gamma_dir in sorted(model_dir.glob("gamma_*")):
        summary_file = gamma_dir / run_tag / "cv_summary.csv"
        if summary_file.exists():
            comparison_rows.append(pd.read_csv(summary_file))
    if comparison_rows:
        comparison = pd.concat(comparison_rows, ignore_index=True)
        comparison = comparison.sort_values("Gamma")
        comparison_path = model_dir / run_tag / "gamma_comparison.csv"
        comparison_path.parent.mkdir(parents=True, exist_ok=True)
        comparison.to_csv(comparison_path, index=False)


def run_fold(
    args: argparse.Namespace, settings: dict[str, Any], device: torch.device, fold: int
) -> None:
    train_csv = SPLIT_DIR / f"fold_{fold}" / "train.csv"
    val_csv = SPLIT_DIR / f"fold_{fold}" / "val.csv"
    if not train_csv.exists() or not val_csv.exists():
        raise FileNotFoundError(f"Missing split CSV for fold {fold}: {train_csv} or {val_csv}")

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    verify_patient_split(fold, train_df, val_df)
    verify_official_test_patient_separation(
        pd.concat([train_df[["Patient ID"]], val_df[["Patient ID"]]], ignore_index=True)
    )
    print(
        f"\n[Fold {fold}] Train {len(train_df):,} images / "
        f"{train_df['Patient ID'].nunique():,} patients | "
        f"Val {len(val_df):,} images / {val_df['Patient ID'].nunique():,} patients"
    )

    pos_weight, weight_report = calculate_pos_weight(train_df)
    train_loader = make_loader(train_csv, settings, shuffle=True)
    val_loader = make_loader(val_csv, settings, shuffle=False)

    use_amp = bool(settings["amp"]) and device.type == "cuda"
    model, optimizer, scheduler, criterion, scaler = engine.build_training_components(
        args.model,
        settings,
        device,
        gamma=args.gamma,
        epochs=int(settings["epochs"]),
        pos_weight=pos_weight,
        use_amp=use_amp,
    )

    gamma_tag = f"gamma_{args.gamma:g}"
    checkpoint_dir = CHECKPOINT_ROOT / args.model / gamma_tag / args.run_tag / f"fold_{fold}"
    log_dir = LOG_ROOT / args.model / gamma_tag / args.run_tag / f"fold_{fold}"
    metrics_dir = REPORT_ROOT / args.model / gamma_tag / args.run_tag
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    weight_report.to_csv(metrics_dir / f"pos_weight_fold_{fold}.csv", index=False)

    best_auroc = -float("inf")
    best_epoch = 0
    best_summary: dict[str, float] | None = None
    best_per_class: list[dict[str, float | str | int]] | None = None
    epochs_without_improvement = 0
    history_rows: list[dict[str, Any]] = []
    best_checkpoint_path = checkpoint_dir / "best_model.pth"

    for epoch in range(1, int(settings["epochs"]) + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            use_amp,
            max_batches=args.max_train_batches,
        )
        val_loss, val_summary, val_per_class = validate(
            model,
            val_loader,
            criterion,
            device,
            use_amp,
            ece_bins=int(settings["ece_bins"]),
            max_batches=args.max_val_batches,
        )
        scheduler.step()

        learning_rates = [float(group["lr"]) for group in optimizer.param_groups]
        row = {
            "Epoch": epoch,
            "Train_Loss": train_loss,
            "Val_Loss": val_loss,
            "Val_AUROC": val_summary["AUROC"],
            "Val_AUPRC": val_summary["AUPRC"],
            "Val_ECE": val_summary["ECE"],
            "AUROC_Valid_Classes": val_summary["AUROC_Valid_Classes"],
            "Backbone_LR": learning_rates[0] if learning_rates else math.nan,
            "Classifier_LR": learning_rates[1] if len(learning_rates) > 1 else math.nan,
        }
        history_rows.append(row)
        pd.DataFrame(history_rows).to_csv(log_dir / "history.csv", index=False)

        print(
            f"[Fold {fold}] Epoch {epoch:02d}/{settings['epochs']} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"AUROC={val_summary['AUROC']:.4f} | "
            f"AUPRC={val_summary['AUPRC']:.4f} | ECE={val_summary['ECE']:.4f}"
        )

        current_auroc = val_summary["AUROC"]
        improved = math.isfinite(current_auroc) and (
            current_auroc > best_auroc + float(settings["min_delta"])
        )
        if improved:
            best_auroc = current_auroc
            best_epoch = epoch
            best_summary = val_summary
            best_per_class = val_per_class
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_name": args.model,
                    "model_state_dict": model.state_dict(),
                    "num_classes": len(DISEASES),
                    "diseases": DISEASES,
                    "gamma": float(args.gamma),
                    "fold": int(fold),
                    "best_epoch": int(epoch),
                    "best_val_auroc": float(val_summary["AUROC"]),
                    "best_val_auprc": float(val_summary["AUPRC"]),
                    "best_val_ece": float(val_summary["ECE"]),
                    "use_clahe": bool(settings["use_clahe"]),
                    "config": settings,
                },
                best_checkpoint_path,
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= int(settings["patience"]):
            print(
                f"[Fold {fold}] Early stopping at epoch {epoch}; "
                f"best epoch={best_epoch}, best AUROC={best_auroc:.4f}"
            )
            break

    if best_summary is None or best_per_class is None:
        raise RuntimeError(
            f"Fold {fold}: no finite validation AUROC was obtained. "
            "For a debug run, increase --max-val-batches or use a full validation pass."
        )

    fold_row = {
        "Model": args.model,
        "Gamma": float(args.gamma),
        "Fold": int(fold),
        "Best_Epoch": int(best_epoch),
        "Best_Val_AUROC": float(best_summary["AUROC"]),
        "Best_Val_AUPRC": float(best_summary["AUPRC"]),
        "Best_Val_ECE": float(best_summary["ECE"]),
        "Train_Images": int(len(train_df)),
        "Validation_Images": int(len(val_df)),
        "Train_Patients": int(train_df["Patient ID"].nunique()),
        "Validation_Patients": int(val_df["Patient ID"].nunique()),
        "Checkpoint": str(best_checkpoint_path.relative_to(ROOT)),
        "CLAHE": bool(settings["use_clahe"]),
    }
    class_rows = [
        {"Model": args.model, "Gamma": float(args.gamma), "Fold": int(fold), **row}
        for row in best_per_class
    ]
    update_fold_reports(metrics_dir, fold_row, class_rows, fold, args.run_tag)
    print(f"[Fold {fold}] Best checkpoint: {best_checkpoint_path}")


def main() -> None:
    args = parse_args()
    if len(set(args.folds)) != len(args.folds) or any(
        fold not in range(1, 6) for fold in args.folds
    ):
        raise ValueError("--folds must contain unique fold numbers from 1 to 5")
    validate_run_tag(args.run_tag)

    config = load_config(args.config)
    settings = resolve_settings(args, config)
    device = select_device(str(settings["device"]))

    print("=" * 72)
    print("CXR14 Training Configuration")
    print("=" * 72)
    print(f"Model: {args.model} | gamma: {args.gamma:g} | folds: {args.folds}")
    print(f"Device: {device} | AMP: {bool(settings['amp']) and device.type == 'cuda'}")
    print(
        f"Epochs: {settings['epochs']} | Batch size: {settings['batch_size']} | Patience: {settings['patience']}"
    )
    print(
        f"CLAHE: {settings['use_clahe']} ({'precomputed images' if settings['use_clahe'] else 'original images'}) | Pretrained: {settings['pretrained']}"
    )
    if args.max_train_batches or args.max_val_batches:
        print(
            "WARNING: batch limits are enabled; this is a smoke/debug run, not a reportable experiment."
        )

    for fold in args.folds:
        fold_seed = int(settings["seed"]) + int(fold)
        set_seed(fold_seed)
        run_fold(args, settings, device, fold)

    print("\nRequested folds completed.")
    print(f"Checkpoints: {CHECKPOINT_ROOT / args.model / f'gamma_{args.gamma:g}' / args.run_tag}")
    print(f"Reports: {REPORT_ROOT / args.model / f'gamma_{args.gamma:g}' / args.run_tag}")


if __name__ == "__main__":
    main()
