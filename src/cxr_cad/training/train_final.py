#!/usr/bin/env python3
"""Fit a model on the full NIH Train/Val set without early stopping.

The default epoch count comes from the five validation folds. An explicit
epoch count overrides the estimate after the fold metrics are validated.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from cxr_cad.constants import DISEASES, SUPPORTED_MODELS
from cxr_cad.data.manifests import (
    CLAHE_IMAGE_DIR,
    IMAGE_DIR,
    METADATA_CSV,
    N_SPLITS,
    SPLIT_COLUMNS,
    SPLIT_DIR,
    TEST_LIST,
    TRAIN_VAL_LIST,
    read_image_list,
    validate_fold_numbers,
)
from cxr_cad.paths import ROOT, report_path
from cxr_cad.training import engine, split_validation
from cxr_cad.training.config import (
    add_training_arguments,
    load_config,
    training_settings,
    validate_run_tag,
)
from cxr_cad.training.engine import select_device, set_seed, train_one_epoch
from cxr_cad.training.split_validation import verify_patient_split

CHECKPOINT_ROOT = ROOT / "checkpoints" / "final"
LOG_ROOT = ROOT / "logs" / "training_final"
REPORT_ROOT = ROOT / "reports" / "training_final"

CV_REPORT_ROOT = ROOT / "reports" / "cross_validation"
DEFAULT_CV_METRICS = {
    model: CV_REPORT_ROOT / f"{model}_fold_metrics.csv" for model in SUPPORTED_MODELS
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a final CXR14 model on the complete official Train/Val set."
    )
    add_training_arguments(parser)
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override automatic epoch count derived from the 5-fold Best_Epoch values.",
    )
    parser.add_argument(
        "--cv-fold-metrics",
        type=Path,
        default=None,
        help="Optional path to this model's completed 5-fold fold_metrics.csv.",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-tag", type=str, default="final_off")
    parser.add_argument(
        "--clahe",
        action="store_true",
        help="Use precomputed data/images-224-clahe (not the default selected setting).",
    )
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA mixed precision.")
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume from a last_checkpoint.pth created by this script.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow starting over in an output directory that already has a checkpoint.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate split, Test patient separation, and epoch selection without training.",
    )
    return parser.parse_args()


def resolve_settings(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    return training_settings(args, config, final=True)


def load_complete_trainval() -> tuple[pd.DataFrame, Path]:
    """Verify all five partitions before publishing the complete training manifest."""
    official_images = set(read_image_list(TRAIN_VAL_LIST))
    validation_images = set()
    reference = None
    id_types = {"Image Index": "string", "Patient ID": "string"}
    for fold in range(1, N_SPLITS + 1):
        fold_dir = SPLIT_DIR / f"fold_{fold}"
        train = pd.read_csv(fold_dir / "train.csv", dtype=id_types)
        validation = pd.read_csv(fold_dir / "val.csv", dtype=id_types)
        verify_patient_split(fold, train, validation)

        current = pd.concat([train, validation], ignore_index=True)[SPLIT_COLUMNS]
        current = current.sort_values("Image Index", ignore_index=True)
        if reference is None:
            if set(current["Image Index"]) != official_images:
                raise RuntimeError("Fold 1 does not match the official Train/Val list")
            reference = current
        elif not current.equals(reference):
            raise RuntimeError(f"Fold {fold} images, patient IDs, or labels differ from Fold 1")

        held_out = set(validation["Image Index"])
        if validation_images & held_out:
            raise RuntimeError(f"Fold {fold} repeats validation images from an earlier fold")
        validation_images.update(held_out)

    if validation_images != official_images:
        raise RuntimeError("Validation folds do not cover the official Train/Val list")
    return reference, SPLIT_DIR / "final_trainval.csv"


def verify_test_patient_separation(trainval: pd.DataFrame) -> None:
    split_validation.verify_test_patient_separation(trainval, METADATA_CSV, TEST_LIST)


def calculate_pos_weight(df: pd.DataFrame) -> tuple[torch.Tensor, pd.DataFrame]:
    return engine.calculate_pos_weight(df, dtype=np.float64)


def derive_final_epochs(model_name: str, cv_metrics_path: Path) -> tuple[int, float]:
    """Return the final epoch count and the mean best epoch across five folds."""
    if not cv_metrics_path.is_file():
        raise FileNotFoundError(
            f"Completed 5-fold metrics not found: {cv_metrics_path}. "
            "Pass --cv-fold-metrics to specify the completed fold metrics file."
        )
    metrics = pd.read_csv(cv_metrics_path)
    required = {"Fold", "Best_Epoch"}
    missing = required - set(metrics.columns)
    if missing:
        raise ValueError(f"CV metrics file is missing columns: {sorted(missing)}")

    if "Model" in metrics and not metrics["Model"].eq(model_name).fillna(False).all():
        raise ValueError(f"CV metrics do not match model {model_name}")
    folds = validate_fold_numbers(metrics["Fold"])
    if folds.duplicated().any():
        raise ValueError(
            f"{cv_metrics_path} must contain exactly one completed row for each Fold 1-5"
        )
    best_epochs = pd.to_numeric(metrics["Best_Epoch"], errors="coerce")
    if best_epochs.isna().any() or (best_epochs < 1).any() or (best_epochs % 1 != 0).any():
        raise ValueError("CV Best_Epoch values must be positive integers")

    mean_best_epoch = float(best_epochs.mean())
    # Each CV epoch sees four fifths of the full training set.
    unrounded_epochs = mean_best_epoch * 0.8
    final_epochs = max(1, int(math.floor(unrounded_epochs + 0.5)))
    return final_epochs, mean_best_epoch


def make_train_loader(csv_path: Path, image_dir: Path, settings: dict[str, Any]) -> DataLoader:
    return engine.make_loader(csv_path, image_dir, settings, shuffle=True)


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp_path)
    os.replace(temp_path, path)


def main() -> None:
    args = parse_args()
    validate_run_tag(args.run_tag)

    config = load_config(args.config)
    settings = resolve_settings(args, config)
    device = select_device(str(settings["device"]))
    set_seed(int(settings["seed"]))

    cv_metrics_path = args.cv_fold_metrics or DEFAULT_CV_METRICS[args.model]
    final_epochs, mean_best_epoch = derive_final_epochs(args.model, cv_metrics_path)
    if args.epochs is not None:
        if args.epochs < 1:
            raise ValueError("--epochs must be >= 1")
        final_epochs = int(args.epochs)

    train_val, train_val_csv = load_complete_trainval()
    verify_test_patient_separation(train_val)

    image_dir = CLAHE_IMAGE_DIR if settings["use_clahe"] else IMAGE_DIR
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    pos_weight, pos_weight_report = calculate_pos_weight(train_val)

    gamma = 0.0
    use_amp = bool(settings["amp"]) and device.type == "cuda"

    if args.dry_run:
        print("=" * 76)
        print("CXR14 FINAL TRAINING DRY RUN: PASS")
        print("=" * 76)
        print(f"Model: {args.model} | Gamma: {gamma:g} | CLAHE: {settings['use_clahe']}")
        print(
            f"Train/Val: {len(train_val):,} images / {train_val['Patient ID'].nunique():,} patients"
        )
        print(f"CV metrics: {cv_metrics_path}")
        print(f"Mean Best_Epoch: {mean_best_epoch:.3f}")
        print(f"Final epochs: {final_epochs}")
        print(f"Device: {device} | AMP: {use_amp} | Batch size: {settings['batch_size']}")
        print(f"Image directory: {image_dir}")
        print("Official Test data was used only for patient-separation verification.")
        print("No model was instantiated and no training was started.")
        return

    run_root = Path(args.run_tag)
    checkpoint_dir = CHECKPOINT_ROOT / args.model / "gamma_0" / run_root
    log_dir = LOG_ROOT / args.model / run_root
    report_dir = REPORT_ROOT / args.model / run_root
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    final_checkpoint_path = checkpoint_dir / "final_model.pth"
    last_checkpoint_path = checkpoint_dir / "last_checkpoint.pth"
    history_path = log_dir / "history.csv"
    summary_path = report_dir / "final_training_summary.json"
    weight_report_path = report_dir / "pos_weight_trainval.csv"

    if final_checkpoint_path.exists() and not args.overwrite and args.resume is None:
        raise FileExistsError(
            f"Final checkpoint already exists: {final_checkpoint_path}. "
            "Use a new --run-tag, --overwrite, or --resume."
        )

    # Defer writing the manifest until all checks and the dry-run exit have passed.
    train_val.to_csv(train_val_csv, index=False)
    print(f"Verified full Train/Val manifest: {train_val_csv}")
    pos_weight_report.to_csv(weight_report_path, index=False)
    loader = make_train_loader(train_val_csv, image_dir, settings)

    model, optimizer, scheduler, criterion, scaler = engine.build_training_components(
        args.model,
        settings,
        device,
        gamma=gamma,
        epochs=final_epochs,
        pos_weight=pos_weight,
        use_amp=use_amp,
    )

    start_epoch = 1
    history_rows: list[dict[str, Any]] = []
    if args.resume is not None:
        if not args.resume.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")
        resume_state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if resume_state.get("model_name") != args.model:
            raise ValueError("Resume checkpoint model_name does not match --model")
        if bool(resume_state.get("use_clahe", False)) != bool(settings["use_clahe"]):
            raise ValueError("Resume checkpoint CLAHE setting does not match this run")
        model.load_state_dict(resume_state["model_state_dict"])
        optimizer.load_state_dict(resume_state["optimizer_state_dict"])
        scheduler.load_state_dict(resume_state["scheduler_state_dict"])
        if resume_state.get("scaler_state_dict"):
            scaler.load_state_dict(resume_state["scaler_state_dict"])
        start_epoch = int(resume_state["epoch"]) + 1
        if start_epoch > final_epochs:
            raise ValueError(
                f"Checkpoint already completed epoch {start_epoch - 1}, "
                f"which is >= requested final_epochs={final_epochs}"
            )
        if history_path.is_file():
            history_rows = pd.read_csv(history_path).to_dict("records")
        print(f"Resumed from {args.resume} at epoch {start_epoch}/{final_epochs}")

    steps_per_epoch = math.ceil(len(train_val) / int(settings["batch_size"]))
    print("=" * 76)
    print("CXR14 FINAL TRAINING")
    print("=" * 76)
    print(f"Model: {args.model} | Gamma: {gamma:g} (weighted BCE)")
    print(f"Train/Val images: {len(train_val):,} | Patients: {train_val['Patient ID'].nunique():,}")
    print(f"Device: {device} | AMP: {use_amp}")
    print(f"Image directory: {image_dir}")
    print(f"CLAHE: {settings['use_clahe']} | Augmentation: False")
    print(f"CV metrics source: {cv_metrics_path}")
    print(f"Mean CV Best_Epoch: {mean_best_epoch:.3f} | x 0.8 => {mean_best_epoch * 0.8:.3f}")
    print(f"Final epochs: {final_epochs} | Batch size: {settings['batch_size']}")
    print(
        f"Batches/epoch: {steps_per_epoch:,} | Planned optimizer steps: {steps_per_epoch * final_epochs:,}"
    )
    print("Validation / Early Stopping: NOT USED (full Train+Val final fit)")
    print(f"Checkpoint: {final_checkpoint_path}")

    start_time = time.perf_counter()
    total_optimizer_steps = 0

    for epoch in range(start_epoch, final_epochs + 1):
        epoch_start = time.perf_counter()
        train_loss, epoch_steps = train_one_epoch(
            model, loader, criterion, optimizer, scaler, device, use_amp
        )
        scheduler.step()
        total_optimizer_steps += epoch_steps
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_seconds = time.perf_counter() - epoch_start

        learning_rates = [float(group["lr"]) for group in optimizer.param_groups]
        row = {
            "Epoch": epoch,
            "Final_Epochs": final_epochs,
            "Train_Loss": train_loss,
            "Backbone_LR_After_Step": learning_rates[0] if learning_rates else math.nan,
            "Classifier_LR_After_Step": learning_rates[1] if len(learning_rates) > 1 else math.nan,
            "Optimizer_Steps": epoch_steps,
            "Epoch_Seconds": epoch_seconds,
            "CLAHE": bool(settings["use_clahe"]),
        }
        history_rows.append(row)
        pd.DataFrame(history_rows).to_csv(history_path, index=False)

        resume_payload = {
            "model_name": args.model,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "epoch": epoch,
            "final_epochs": final_epochs,
            "gamma": gamma,
            "use_clahe": bool(settings["use_clahe"]),
            "diseases": DISEASES,
            "num_classes": len(DISEASES),
            "config": settings,
        }
        atomic_torch_save(resume_payload, last_checkpoint_path)

        print(
            f"Epoch {epoch:02d}/{final_epochs} | train_loss={train_loss:.5f} | "
            f"steps={epoch_steps:,} | time={epoch_seconds / 60:.1f} min | "
            f"LR(backbone/classifier)={learning_rates[0]:.2e}/{learning_rates[1] if len(learning_rates) > 1 else float('nan'):.2e}",
            flush=True,
        )

    total_seconds = time.perf_counter() - start_time
    final_payload = {
        "model_name": args.model,
        "model_state_dict": model.state_dict(),
        "num_classes": len(DISEASES),
        "diseases": DISEASES,
        "gamma": gamma,
        "use_clahe": bool(settings["use_clahe"]),
        "final_epochs": final_epochs,
        "mean_cv_best_epoch": mean_best_epoch,
        "epoch_factor": 0.8,
        "trainval_images": int(len(train_val)),
        "trainval_patients": int(train_val["Patient ID"].nunique()),
        "pos_weight": pos_weight.cpu().tolist(),
        "image_dir": str(image_dir.relative_to(ROOT)),
        "training_manifest": str(train_val_csv.relative_to(ROOT)),
        "config": settings,
        "training_method": "full official Train+Val; no validation split; no early stopping",
    }
    atomic_torch_save(final_payload, final_checkpoint_path)

    summary = {
        "model": args.model,
        "gamma": gamma,
        "clahe": bool(settings["use_clahe"]),
        "trainval_images": int(len(train_val)),
        "trainval_patients": int(train_val["Patient ID"].nunique()),
        "mean_cv_best_epoch": mean_best_epoch,
        "epoch_factor": 0.8,
        "final_epochs": final_epochs,
        "batch_size": int(settings["batch_size"]),
        "batches_per_epoch": steps_per_epoch,
        "planned_optimizer_steps": steps_per_epoch * final_epochs,
        "completed_optimizer_steps_this_run": total_optimizer_steps,
        "total_seconds_this_run": total_seconds,
        "device": str(device),
        "amp": use_amp,
        "cv_fold_metrics": report_path(cv_metrics_path),
        "checkpoint": str(final_checkpoint_path.relative_to(ROOT)),
        "history": str(history_path.relative_to(ROOT)),
        "pos_weight_report": str(weight_report_path.relative_to(ROOT)),
        "training_manifest": str(train_val_csv.relative_to(ROOT)),
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print("\nFinal training completed.")
    print(f"Final model: {final_checkpoint_path}")
    print(f"Last resumable checkpoint: {last_checkpoint_path}")
    print(f"Training history: {history_path}")
    print(f"pos_weight report: {weight_report_path}")
    print(f"Summary: {summary_path}")
    print("Note: no Test images were loaded or evaluated by this script.")


if __name__ == "__main__":
    main()
