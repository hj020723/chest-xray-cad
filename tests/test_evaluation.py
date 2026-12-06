"""Regression checks for scoring and inference with synthetic inputs."""

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import TensorDataset

from cxr_cad.calibration.transforms import sigmoid
from cxr_cad.constants import DISEASES, NUM_CLASSES
from cxr_cad.evaluation.analyze_subgroups import PREFIX, select_errors
from cxr_cad.evaluation.evaluate_chexpert import evaluate
from cxr_cad.evaluation.evaluate_nih import calibrated_probabilities, metric_rows
from cxr_cad.evaluation.metrics import bin_indices, binary_ece, compute_multilabel_metrics
from cxr_cad.evaluation.prediction import predict_logits
from cxr_cad.evaluation.select_operating_points import (
    DEFAULT_OOF,
    choose_thresholds,
    confusion_metrics,
    load_oof_model,
)


def test_ece_includes_exact_bin_boundaries_and_one():
    probabilities = np.array([0.0, 0.25, 0.5, 1.0])
    np.testing.assert_array_equal(bin_indices(probabilities, 2), [0, 0, 1, 1])
    assert binary_ece([0, 1, 0, 1], probabilities, 2) == pytest.approx(0.3125)


def test_undefined_auc_does_not_remove_other_metrics():
    labels = np.array([[0, 0], [1, 0]])
    scores = np.array([[0.1, 0.2], [0.9, 0.2]])
    summary, rows = compute_multilabel_metrics(labels, scores, ["a", "b"])
    assert summary["AUROC_Valid_Classes"] == 1
    assert summary["AUROC"] == 1
    assert summary["AUPRC"] == 0.5
    assert summary["ECE"] == pytest.approx(0.15)
    assert np.isnan(rows[1]["AUROC"])


def test_evaluation_report_distinguishes_global_and_macro_ece():
    labels = np.zeros((2, NUM_CLASSES))
    labels[:, : NUM_CLASSES // 2] = 1
    scores = np.full_like(labels, 0.5)
    summary, rows = metric_rows(labels, scores, "model", "platt")
    assert len(rows) == NUM_CLASSES
    assert summary["Global_ECE"] == 0
    assert summary["Mean_Per_Disease_ECE"] == 0.5


def test_calibration_before_averaging_views():
    original_logits, flipped_logits = np.array([[-2.0, 0.0]]), np.array([[1.0, 3.0]])
    slopes, intercepts = np.array([1.0, 2.0]), np.array([-0.5, 0.25])
    results = calibrated_probabilities(original_logits, flipped_logits, 2.0, slopes, intercepts)
    expected = (
        sigmoid(original_logits * slopes + intercepts)
        + sigmoid(flipped_logits * slopes + intercepts)
    ) / 2
    np.testing.assert_array_equal(results["platt_tta"], expected)
    assert list(results) == [
        "raw",
        "temperature",
        "platt",
        "raw_tta",
        "temperature_tta",
        "platt_tta",
    ]


def test_highest_youden_tie_and_inclusive_threshold():
    labels = np.array([1, 0, 1, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    chosen = choose_thresholds(labels, scores)
    assert chosen["YoudenJ"]["Threshold"] == 0.9
    assert chosen["Sensitivity90"]["Threshold"] == 0.7
    assert chosen["Specificity90"]["Threshold"] == 0.9
    assert confusion_metrics(labels, scores, 0.9)["TP"] == 1


def test_batched_logits_preserve_order_and_horizontal_flip():
    images = torch.arange(3 * NUM_CLASSES, dtype=torch.float32).view(3, 1, 2, -1)
    dataset = TensorDataset(images, torch.zeros(3))
    args = (torch.nn.Flatten(), dataset, torch.device("cpu"), 2, 0, True)
    original, flipped = predict_logits(*args, use_tta=True)
    np.testing.assert_array_equal(original, images.flatten(1).numpy())
    np.testing.assert_array_equal(flipped, images.flip(3).flatten(1).numpy())
    assert predict_logits(*args)[1] is None


@pytest.mark.parametrize("invalid_label", [0.5, 256, np.nan])
def test_invalid_binary_labels_are_rejected_before_casting(invalid_label):
    labels = np.array([invalid_label, 1])
    scores = np.array([0.1, 0.9])
    with pytest.raises(ValueError, match="binary"):
        choose_thresholds(labels, scores)
    with pytest.raises(ValueError, match="binary"):
        confusion_metrics(labels, scores, 0.5)
    with pytest.raises(ValueError, match="binary"):
        compute_multilabel_metrics(labels[:, None], scores[:, None], ["Mass"])


def test_perfect_predictions_have_zero_errors_and_no_review_cases(tmp_path):
    frame = pd.DataFrame({disease: [0, 1] for disease in DISEASES})
    for disease in DISEASES:
        frame[PREFIX + disease] = [0.0, 1.0]
    select_errors(frame, tmp_path)
    counts = pd.read_csv(tmp_path / "error_counts.csv")
    assert len(counts) == 2 * NUM_CLASSES
    assert counts["Count"].eq(0).all()
    assert pd.read_csv(tmp_path / "error_cases.csv").empty


def test_chexpert_rejects_aliases_for_the_same_image(tmp_path):
    source = tmp_path / "valid.csv"
    pd.DataFrame(
        {
            "Frontal/Lateral": ["Frontal", "Frontal"],
            "Path": ["patient01/scan.png", "patient01/./scan.png"],
        }
    ).to_csv(source, index=False)
    with pytest.raises(ValueError, match="Duplicate CheXpert image paths"):
        evaluate(source, tmp_path, tmp_path, 1, "cpu")


def test_oof_patient_cannot_span_validation_folds(tmp_path, monkeypatch):
    path = tmp_path / "oof.csv"
    rows = {
        "Image Index": [f"{index}.png" for index in range(5)],
        "Patient ID": [1, 1, 2, 3, 4],
        "Fold": [1, 2, 3, 4, 5],
        **{disease: 0 for disease in DISEASES},
        **{f"logit_{disease}": 0.0 for disease in DISEASES},
    }
    pd.DataFrame(rows).to_csv(path, index=False)
    monkeypatch.setitem(DEFAULT_OOF, "densenet121", path)
    with pytest.raises(ValueError, match="multiple validation folds"):
        load_oof_model("densenet121")


def test_metadata_join_uses_local_prediction_reference(tmp_path):
    from cxr_cad.evaluation.analyze_subgroups import read_test

    reference = pd.DataFrame(
        {
            "Image Index": ["test.png"],
            "Patient ID": [1],
            **dict.fromkeys(DISEASES, 0),
            **{PREFIX + disease: 0.1 for disease in DISEASES},
        }
    )
    source = tmp_path / "predictions.csv"
    joined = tmp_path / "joined.csv"
    reference.to_csv(source, index=False)
    reference["Patient Age (years)"] = 45
    reference["Patient Gender"] = "F"
    reference["View Position"] = "PA"
    reference.to_csv(joined, index=False)
    assert read_test(joined, source).index.tolist() == ["test.png"]
    reference["Patient ID"] = 2
    reference.to_csv(joined, index=False)
    with pytest.raises(ValueError, match="Patient IDs"):
        read_test(joined, source)
