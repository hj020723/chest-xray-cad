#!/usr/bin/env python3
"""Generate out-of-fold logits from the five NIH validation folds."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from cxr_cad.constants import DISEASES, SUPPORTED_MODELS
from cxr_cad.data.dataset import CXR14Dataset
from cxr_cad.data.manifests import TRAIN_VAL_LIST, read_image_list, validate_fold_numbers
from cxr_cad.evaluation.prediction import predict_logits
from cxr_cad.models.backbones import build_model
from cxr_cad.paths import ROOT

DEFAULT_FOLD_METRICS = {
    model: f"reports/cross_validation/{model}_fold_metrics.csv" for model in SUPPORTED_MODELS
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract 5-fold out-of-fold logits from existing NIH CXR14 checkpoints."
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=list(DEFAULT_FOLD_METRICS),
    )
    parser.add_argument("--device", default="cuda:0", help="e.g. cuda:0 or cuda:1")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--fold-metrics", default=None)
    parser.add_argument("--image-dir", default="data/images-224")
    parser.add_argument("--output-dir", default="reports/oof")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA autocast")
    return parser.parse_args()


def resolve_path(value: str | Path) -> Path:
    return ROOT / value


def extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    """Extract model weights from a raw or nested state dict."""
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Unsupported checkpoint object: {type(checkpoint).__name__}")

    state_dict = None
    for key in (
        "model_state_dict",
        "state_dict",
        "model_state",
        "model",
        "weights",
        "net",
    ):
        checkpoint_entry = checkpoint.get(key)
        if (
            isinstance(checkpoint_entry, dict)
            and checkpoint_entry
            and all(isinstance(tensor, torch.Tensor) for tensor in checkpoint_entry.values())
        ):
            state_dict = checkpoint_entry
            break

    if (
        state_dict is None
        and checkpoint
        and all(isinstance(tensor, torch.Tensor) for tensor in checkpoint.values())
    ):
        state_dict = checkpoint

    if state_dict is None:
        keys = list(checkpoint.keys())[:30]
        raise KeyError(f"Could not locate model weights in checkpoint. Top-level keys: {keys}")

    # Strip the distributed wrapper prefix only when all keys share it.
    if state_dict and all(parameter_name.startswith("module.") for parameter_name in state_dict):
        state_dict = {
            parameter_name[len("module.") :]: tensor
            for parameter_name, tensor in state_dict.items()
        }

    return state_dict


def load_fold_metrics(path: Path) -> pd.DataFrame:
    """Return one checkpoint per fold, sorted by fold number."""
    if not path.is_file():
        raise FileNotFoundError(f"Fold metrics CSV not found: {path}")
    frame = pd.read_csv(path)
    required = {"Fold", "Checkpoint"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    frame["Fold"] = validate_fold_numbers(frame["Fold"])
    if frame["Fold"].duplicated().any():
        raise ValueError(f"Duplicate Fold rows found in {path}")
    checkpoints = frame["Checkpoint"].astype("string").str.strip()
    if checkpoints.isna().any() or checkpoints.eq("").any() or checkpoints.duplicated().any():
        raise ValueError(f"Expected a distinct checkpoint path for each fold in {path}")
    frame["Checkpoint"] = checkpoints
    return frame.sort_values("Fold")


def _check_checkpoint_metadata(checkpoint: dict, model_name: str, fold: int) -> None:
    """Reject mismatched CV checkpoints while allowing raw state dictionaries."""
    for key, expected in (("model_name", model_name), ("fold", fold), ("diseases", DISEASES)):
        if key in checkpoint and checkpoint[key] != expected:
            raise ValueError(f"Fold {fold}: checkpoint {key} does not match {model_name} fold data")


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if args.num_workers < 0:
        raise ValueError("--num-workers cannot be negative")

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    device = torch.device(args.device)
    if device.type == "cuda":
        device_index = device.index if device.index is not None else torch.cuda.current_device()
        if device_index >= torch.cuda.device_count():
            raise RuntimeError(
                f"Requested {args.device}, but only {torch.cuda.device_count()} CUDA device(s) exist."
            )
        torch.cuda.set_device(device_index)

    fold_metrics_path = resolve_path(args.fold_metrics or DEFAULT_FOLD_METRICS[args.model])
    fold_metrics = load_fold_metrics(fold_metrics_path)

    image_dir = resolve_path(args.image_dir)
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    model_output_dir = resolve_path(args.output_dir) / args.model
    model_output_dir.mkdir(parents=True, exist_ok=True)

    amp_enabled = device.type == "cuda" and not args.no_amp
    fold_predictions: list[pd.DataFrame] = []
    image_occurrences: Counter[str] = Counter()
    patient_occurrences: Counter[str] = Counter()

    print("=" * 76)
    print("NIH ChestX-ray14: Out-of-Fold Prediction Extraction")
    print("=" * 76)
    print(f"Model: {args.model}")
    print(f"Device: {device} | AMP: {amp_enabled}")
    print(f"Image directory: {image_dir}")
    print(f"Fold metrics: {fold_metrics_path}")
    print("Official Test split: NOT USED")

    for row in fold_metrics.itertuples(index=False):
        fold = int(row.Fold)
        checkpoint_path = resolve_path(row.Checkpoint)
        validation_path = ROOT / "splits" / f"fold_{fold}" / "val.csv"
        fold_output_path = model_output_dir / f"fold_{fold}_oof.csv.gz"

        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Fold {fold} checkpoint not found: {checkpoint_path}")
        if not validation_path.is_file():
            raise FileNotFoundError(f"Fold {fold} validation CSV not found: {validation_path}")

        print(f"\n[Fold {fold}] Loading validation data and checkpoint")
        dataset = CXR14Dataset(
            csv_path=validation_path,
            image_dir=image_dir,
            use_clahe=False,
        )

        model = build_model(
            args.model,
            num_classes=len(DISEASES),
            pretrained=False,
        )
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        state_dict = extract_state_dict(checkpoint)
        _check_checkpoint_metadata(checkpoint, args.model, fold)
        model.load_state_dict(state_dict, strict=True)
        model.to(device)

        logits, _ = predict_logits(
            model=model,
            dataset=dataset,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            use_amp=amp_enabled,
        )
        probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -80, 80)))

        predictions = dataset.df[["Image Index", "Patient ID", *DISEASES]].copy()
        predictions["Fold"] = fold
        for disease_index, disease in enumerate(DISEASES):
            predictions[f"logit_{disease}"] = logits[:, disease_index]
            predictions[f"prob_{disease}"] = probabilities[:, disease_index]

        predictions.to_csv(fold_output_path, index=False, float_format="%.9g", compression="gzip")
        fold_predictions.append(predictions)

        image_ids = predictions["Image Index"].astype(str).tolist()
        # Count each patient once per fold, even when they have multiple images.
        patient_ids = predictions["Patient ID"].astype(str).unique().tolist()
        image_occurrences.update(image_ids)
        patient_occurrences.update(patient_ids)

        print(
            f"[Fold {fold}] PASS | images={len(predictions):,} | "
            f"patients={len(patient_ids):,} | saved={fold_output_path}"
        )

        del model, checkpoint, state_dict, dataset, logits, probabilities, predictions
        if device.type == "cuda":
            torch.cuda.empty_cache()

    combined = pd.concat(fold_predictions, ignore_index=True)
    combined = combined.sort_values("Image Index").reset_index(drop=True)

    expected_images = set(read_image_list(TRAIN_VAL_LIST))
    observed_images = set(combined["Image Index"].astype(str))

    missing = expected_images - observed_images
    unexpected = observed_images - expected_images
    duplicate_images = [name for name, count in image_occurrences.items() if count != 1]
    duplicate_patients = [
        patient_id for patient_id, count in patient_occurrences.items() if count != 1
    ]

    if missing or unexpected or duplicate_images or duplicate_patients:
        raise AssertionError(
            "OOF coverage validation failed: "
            f"missing_images={len(missing)}, unexpected_images={len(unexpected)}, "
            f"duplicate_images={len(duplicate_images)}, "
            f"patients_in_multiple_val_folds={len(duplicate_patients)}"
        )

    unique_patient_count = combined["Patient ID"].astype(str).nunique()
    if len(combined) != len(expected_images):
        raise AssertionError(
            f"OOF row count {len(combined)} != official Train/Val count {len(expected_images)}"
        )

    combined_output_path = model_output_dir / f"{args.model}_oof.csv.gz"
    combined.to_csv(combined_output_path, index=False, float_format="%.9g", compression="gzip")

    print("\n" + "=" * 76)
    print("OOF EXTRACTION VALIDATION")
    print("=" * 76)
    print(f"OOF rows: {len(combined):,}")
    print(f"Unique images: {len(observed_images):,}")
    print(f"Unique patients: {unique_patient_count:,}")
    print("Each official Train/Val image appears exactly once: PASS")
    print("Each patient appears in exactly one validation fold: PASS")
    print("Official Test images used: 0")
    print(f"Combined OOF file: {combined_output_path}")
    print("OOF extraction completed successfully.")


if __name__ == "__main__":
    main()
