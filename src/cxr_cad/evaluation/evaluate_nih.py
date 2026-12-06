#!/usr/bin/env python3
"""Evaluate final models on the NIH test split using out-of-fold calibration parameters."""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import pandas as pd
import torch

from cxr_cad.calibration.transforms import sigmoid
from cxr_cad.constants import DISEASES
from cxr_cad.constants import SUPPORTED_MODELS as MODELS
from cxr_cad.data.dataset import CXR14Dataset
from cxr_cad.data.manifests import (
    IMAGE_DIR,
    METADATA_CSV,
    SPLIT_COLUMNS,
    SPLIT_DIR,
    TEST_LIST,
    add_binary_labels,
    patient_ids,
    read_image_list,
)
from cxr_cad.evaluation.metrics import DEFAULT_ECE_BINS, binary_ece, compute_multilabel_metrics
from cxr_cad.evaluation.prediction import predict_logits
from cxr_cad.models.backbones import build_model
from cxr_cad.paths import ROOT

TRAINVAL_MANIFEST = SPLIT_DIR / "final_trainval.csv"
TEST_MANIFEST = SPLIT_DIR / "final_test.csv"
FINAL_ROOT = ROOT / "checkpoints" / "final"
CALIB_ROOT = ROOT / "reports" / "calibration"
OUTPUT_ROOT = ROOT / "reports" / "test_evaluation"


def build_test_manifest() -> pd.DataFrame:
    """Check patient separation and image availability before writing the test manifest."""
    if not METADATA_CSV.is_file() or not TEST_LIST.is_file():
        raise FileNotFoundError("Official NIH metadata or Test list is missing")
    test_image_names = read_image_list(TEST_LIST)
    if len(test_image_names) != 25596:
        raise ValueError(
            f"Expected 25,596 unique official Test images; got {len(test_image_names):,}"
        )

    metadata = pd.read_csv(
        METADATA_CSV,
        dtype={"Image Index": "string", "Patient ID": "string"},
    )
    if metadata["Image Index"].duplicated().any():
        raise ValueError("Data_Entry_2017.csv contains duplicate Image Index rows")
    metadata_by_image = metadata.set_index("Image Index", drop=False)
    missing_metadata = set(test_image_names) - set(metadata_by_image.index.astype(str))
    if missing_metadata:
        raise ValueError(
            f"Official Test images missing from metadata: {list(missing_metadata)[:5]}"
        )
    test = metadata_by_image.loc[test_image_names].reset_index(drop=True).copy()

    add_binary_labels(test)

    if test["Patient ID"].isna().any():
        raise ValueError("Official Test set contains missing Patient IDs")
    if len(test) != 25596 or test["Image Index"].nunique() != 25596:
        raise ValueError("Test manifest image count/uniqueness check failed")
    if not TRAINVAL_MANIFEST.is_file():
        raise FileNotFoundError(f"Train/Val manifest not found: {TRAINVAL_MANIFEST}")
    trainval = pd.read_csv(
        TRAINVAL_MANIFEST, usecols=["Patient ID"], dtype={"Patient ID": "string"}
    )
    overlapping_patients = patient_ids(trainval) & patient_ids(test)
    if overlapping_patients:
        raise ValueError(f"Train/Val and Test patient overlap: {list(overlapping_patients)[:10]}")

    missing_images = [name for name in test_image_names if not (IMAGE_DIR / name).is_file()]
    if missing_images:
        raise FileNotFoundError(
            f"{len(missing_images)} official Test image files are missing; examples={missing_images[:5]}"
        )

    # Keep demographics and acquisition metadata out of the local manifest.
    test_manifest = test[SPLIT_COLUMNS].copy()
    TEST_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    test_manifest.to_csv(TEST_MANIFEST, index=False)
    print(
        f"Official Test manifest: PASS | images={len(test_manifest):,} | "
        f"patients={test_manifest['Patient ID'].nunique():,} | Train/Val patient overlap=0"
    )
    return test_manifest


def load_calibration(model_name: str) -> dict[str, Any]:
    path = CALIB_ROOT / model_name / "calibration_parameters.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Calibration parameter file missing: {path}. Run fit_calibrators.py first."
        )
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("model") != model_name:
        raise ValueError(f"Calibration model mismatch in {path}")
    if result.get("diseases") != DISEASES:
        raise ValueError(f"Disease order mismatch in {path}")
    return result


def infer_model(
    model_name: str,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    use_amp: bool,
    use_tta: bool,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    checkpoint_path = FINAL_ROOT / model_name / "gamma_0" / "final_off" / "final_model.pth"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("model_name") != model_name:
        raise ValueError(f"Final checkpoint model mismatch: {checkpoint_path}")
    if checkpoint.get("use_clahe", False):
        raise ValueError(
            f"{model_name} final checkpoint indicates CLAHE=True, but this evaluator expects selected CLAHE OFF pipeline"
        )
    if checkpoint.get("num_classes") != len(DISEASES) or checkpoint.get("diseases") != DISEASES:
        raise ValueError(f"Final checkpoint class schema mismatch: {checkpoint_path}")

    model = build_model(model_name, num_classes=len(DISEASES), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)

    test_dataset = CXR14Dataset(csv_path=TEST_MANIFEST, image_dir=IMAGE_DIR, use_clahe=False)
    original_logits, flipped_logits = predict_logits(
        model, test_dataset, device, batch_size, num_workers, use_amp, use_tta=use_tta
    )
    checkpoint_metadata = {
        "checkpoint": str(checkpoint_path.relative_to(ROOT)),
        "trainval_images": checkpoint.get("trainval_images"),
        "final_epochs": checkpoint.get("final_epochs"),
    }
    del model, checkpoint, test_dataset
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return original_logits, flipped_logits, checkpoint_metadata


def metric_rows(
    y_true: np.ndarray, probability: np.ndarray, model_label: str, method: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Report pooled calibration error separately from the mean across diseases."""
    metrics, rows = compute_multilabel_metrics(y_true, probability, DISEASES)
    identifiers = {"Model": model_label, "Method": method}
    summary = {
        **identifiers,
        "Mean_AUROC": metrics["AUROC"],
        "Mean_AUPRC": metrics["AUPRC"],
        "Mean_Per_Disease_ECE": metrics["ECE"],
        "Global_ECE": binary_ece(y_true, probability),
        "Test_Images": int(y_true.shape[0]),
        "ECE_Bins": DEFAULT_ECE_BINS,
    }
    return summary, [{**identifiers, **row} for row in rows]


def calibrated_probabilities(
    original: np.ndarray,
    flipped: np.ndarray | None,
    temperature: float,
    slopes: np.ndarray,
    intercepts: np.ndarray,
) -> dict[str, np.ndarray]:
    """Calibrate each view independently before averaging probabilities."""

    def calibrate_logits(logits):
        return {
            "raw": sigmoid(logits),
            "temperature": sigmoid(logits / temperature),
            "platt": sigmoid(logits * slopes[None, :] + intercepts[None, :]),
        }

    probabilities = calibrate_logits(original)
    if flipped is not None:
        for method, flipped_probabilities in calibrate_logits(flipped).items():
            probabilities[f"{method}_tta"] = 0.5 * (probabilities[method] + flipped_probabilities)
    return probabilities


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Final once-only evaluation on official NIH Test set."
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-tta", action="store_true", help="Skip horizontal-flip TTA")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("Invalid batch size or number of workers")
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError(
                f"Requested {device}, but only {torch.cuda.device_count()} GPUs are available"
            )
        torch.cuda.set_device(0 if device.index is None else device.index)
    use_amp = device.type == "cuda" and not args.no_amp
    use_tta = not args.no_tta

    print("=" * 76)
    print("FINAL OFFICIAL TEST EVALUATION")
    print("=" * 76)
    print(f"Device: {device} | AMP: {use_amp} | Horizontal Flip TTA: {use_tta}")
    print("This script reads Test labels only for final metrics. It fits no parameters.")

    test_manifest = build_test_manifest()
    y_true = test_manifest[DISEASES].to_numpy(dtype=np.int64)
    probabilities_by_model: dict[str, dict[str, np.ndarray]] = {}
    summaries: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []
    model_metadata: dict[str, Any] = {}

    for model_name in args.models:
        calibration = load_calibration(model_name)
        original_logits, flipped_logits, checkpoint_metadata = infer_model(
            model_name, device, args.batch_size, args.num_workers, use_amp, use_tta
        )
        temperature = float(calibration["temperature_scaling"]["temperature"])
        platt = calibration["per_disease_platt"]
        slopes = np.asarray([platt[label]["slope"] for label in DISEASES], dtype=np.float64)
        intercepts = np.asarray([platt[label]["intercept"] for label in DISEASES], dtype=np.float64)

        method_probabilities = calibrated_probabilities(
            original_logits, flipped_logits, temperature, slopes, intercepts
        )
        probabilities_by_model[model_name] = method_probabilities
        model_metadata[model_name] = {
            **checkpoint_metadata,
            "temperature": temperature,
            "platt_slopes": slopes.tolist(),
            "platt_intercepts": intercepts.tolist(),
        }

        print(f"[{model_name}] Test inference complete.")

    if set(args.models) == set(MODELS):
        common_methods = sorted(
            set(probabilities_by_model[MODELS[0]]) & set(probabilities_by_model[MODELS[1]])
        )
        for method in common_methods:
            ensemble_probability = 0.5 * (
                probabilities_by_model[MODELS[0]][method]
                + probabilities_by_model[MODELS[1]][method]
            )
            probabilities_by_model.setdefault("soft_voting_ensemble", {})[method] = (
                ensemble_probability
            )

    prediction_columns = {}
    for model_name, method_probabilities in probabilities_by_model.items():
        for method, values in method_probabilities.items():
            summary, per_class = metric_rows(y_true, values, model_name, method)
            summaries.append(summary)
            class_rows.extend(per_class)
            for class_index, disease in enumerate(DISEASES):
                prediction_columns[f"{model_name}_{method}_{disease}"] = values[:, class_index]

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary_path = OUTPUT_ROOT / "test_summary.csv"
    per_class_path = OUTPUT_ROOT / "test_per_disease_metrics.csv"
    pd.DataFrame(summaries).to_csv(summary_path, index=False)
    pd.DataFrame(class_rows).to_csv(per_class_path, index=False)

    identifiers = test_manifest[["Image Index", "Patient ID", *DISEASES]]
    predictions = pd.concat(
        [identifiers, pd.DataFrame(prediction_columns, index=test_manifest.index)], axis=1
    )
    prediction_path = OUTPUT_ROOT / "test_predictions.csv"
    predictions.to_csv(prediction_path, index=False, float_format="%.9g")
    (OUTPUT_ROOT / "evaluation_metadata.json").write_text(
        json.dumps(
            {
                "test_images": int(len(test_manifest)),
                "test_patients": int(test_manifest["Patient ID"].nunique()),
                "models": model_metadata,
                "tta_horizontal_flip": use_tta,
                "calibration_fit_source": "OOF predictions from official Train/Val only",
                "test_used_for_calibration_fit": False,
                "ece_bins": DEFAULT_ECE_BINS,
                "metrics": [
                    "macro AUROC",
                    "macro AUPRC (average precision)",
                    "mean per-disease ECE",
                    "global ECE",
                ],
                "warning": "Do not adjust models, calibrators, thresholds, or preprocessing based on these Test results and then report the same Test metrics as unbiased.",
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print("\n" + "=" * 76)
    print("OFFICIAL TEST EVALUATION COMPLETED")
    print(pd.DataFrame(summaries).to_string(index=False))
    print(f"Summary: {summary_path}")
    print(f"Per-disease metrics: {per_class_path}")
    print(f"Predictions: {prediction_path}")
    print("Official Test was not used to fit calibration parameters.")


if __name__ == "__main__":
    main()
