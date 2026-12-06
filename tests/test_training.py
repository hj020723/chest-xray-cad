"""CPU regression tests for cross-validation and final training."""

import sys

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from cxr_cad.constants import DISEASES
from cxr_cad.training import engine, split_validation, train_cv, train_final
from cxr_cad.training.config import DEFAULT_CONFIG, load_config, validate_run_tag
from cxr_cad.training.losses import FocalLossWithLogits


def test_training_modes_keep_distinct_overrides(monkeypatch):
    config = {**load_config(DEFAULT_CONFIG), "use_clahe": True}
    args = ["train_cv", "--model", "densenet121", "--epochs", "2", "--no-amp"]
    monkeypatch.setattr(sys, "argv", [*args, "--gamma", "0"])
    cv_settings = train_cv.resolve_settings(train_cv.parse_args(), config)
    monkeypatch.setattr(sys, "argv", args)
    final_settings = train_final.resolve_settings(train_final.parse_args(), config)
    assert cv_settings["use_clahe"] and not final_settings["use_clahe"]
    assert not cv_settings["amp"] and not final_settings["amp"]
    assert cv_settings["epochs"] == 2
    # Final training applies --epochs after validating the fold metrics.
    assert final_settings["epochs"] == config["epochs"]


def test_class_weight_reports_preserve_precision():
    frame = pd.DataFrame({label: [0, 1, 0] for label in DISEASES})
    for module, dtype in [(train_cv, np.float32), (train_final, np.float64)]:
        weights, report = module.calculate_pos_weight(frame)
        assert torch.equal(weights, torch.full_like(weights, 2.0))
        assert report["Prevalence"].dtype == dtype
        assert list(report.Disease) == DISEASES
    frame[DISEASES[0]] = 0
    with pytest.raises(ValueError, match=DISEASES[0]):
        engine.calculate_pos_weight(frame)


def test_shared_epoch_matches_weighted_bce_and_respects_batch_limit():
    inputs = torch.tensor([[1.0], [2.0], [-1.0]])
    targets = torch.tensor([[0.0], [1.0], [1.0]])
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=2)
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(1.0)
    criterion = FocalLossWithLogits(gamma=0, pos_weight=[2.0])
    args = (
        model,
        loader,
        criterion,
        torch.optim.SGD(model.parameters(), lr=0.0),
        torch.amp.GradScaler("cuda", enabled=False),
        torch.device("cpu"),
        False,
    )
    loss, steps = train_final.train_one_epoch(*args)
    assert steps == 2
    assert loss == pytest.approx(criterion(inputs, targets).item())
    assert train_cv.train_one_epoch(*args, max_batches=1) == pytest.approx(
        criterion(inputs[:2], targets[:2]).item()
    )


def test_padded_patient_id_cannot_hide_test_leakage(tmp_path):
    metadata = tmp_path / "metadata.csv"
    names = tmp_path / "test.txt"
    metadata.write_text("Image Index,Patient ID\ntest.png,7\n")
    names.write_text("test.png\n")
    with pytest.raises(RuntimeError, match="overlap"):
        split_validation.verify_test_patient_separation(
            pd.DataFrame({"Patient ID": ["00000007"]}), metadata, names
        )


@pytest.fixture
def training_folds(tmp_path, monkeypatch):
    data = pd.DataFrame(
        {
            "Image Index": [f"{i}.png" for i in range(5)],
            "Patient ID": [f"{i:03d}" for i in range(5)],
            **{label: [0, 1, 0, 1, 0] for label in DISEASES},
        }
    )
    for index in data.index:
        fold_dir = tmp_path / f"fold_{index + 1}"
        fold_dir.mkdir()
        data.drop(index).to_csv(fold_dir / "train.csv", index=False)
        data.loc[[index]].to_csv(fold_dir / "val.csv", index=False)
    for attribute, content in (
        ("TRAIN_VAL_LIST", "\n".join(data["Image Index"])),
        ("TEST_LIST", "test.png\n"),
        ("METADATA_CSV", "Image Index,Patient ID\ntest.png,6\n"),
    ):
        path = tmp_path / attribute
        path.write_text(content)
        monkeypatch.setattr(train_final, attribute, path)
    monkeypatch.setattr(train_final, "SPLIT_DIR", tmp_path)
    return tmp_path


def test_repeated_validation_fold_is_rejected(training_folds):
    for name in ("train.csv", "val.csv"):
        (training_folds / "fold_5" / name).write_bytes(
            (training_folds / "fold_1" / name).read_bytes()
        )
    with pytest.raises(RuntimeError, match="repeats validation"):
        train_final.load_complete_trainval()


def test_changed_fold_labels_are_rejected(training_folds):
    path = training_folds / "fold_3" / "val.csv"
    frame = pd.read_csv(path, dtype={"Patient ID": "string"})
    frame["Mass"] = 1
    frame.to_csv(path, index=False)
    with pytest.raises(RuntimeError, match="labels differ"):
        train_final.load_complete_trainval()


def test_final_dry_run_leaves_manifest_untouched(training_folds, monkeypatch):
    manifest = training_folds / "final_trainval.csv"
    manifest.write_text("placeholder")
    monkeypatch.setattr(train_final, "IMAGE_DIR", training_folds)
    monkeypatch.setattr(
        sys, "argv", ["train_final", "--model", "densenet121", "--device", "cpu", "--dry-run"]
    )
    train_final.main()
    assert manifest.read_text() == "placeholder"


@pytest.mark.parametrize("name", ["densenet121", "efficientnet_b0"])
def test_optimizer_groups_cover_trainable_parameters_once(name):
    from cxr_cad.models.backbones import build_model, get_parameter_groups

    model = build_model(name, pretrained=False)
    groups = get_parameter_groups(model)
    assert [group["lr"] for group in groups] == [1e-4, 5e-4]
    parameter_ids = [id(parameter) for group in groups for parameter in group["params"]]
    assert len(parameter_ids) == len(set(parameter_ids)) == len(list(model.parameters()))
    model.features.requires_grad_(False)
    classifier_groups = get_parameter_groups(model)
    assert len(classifier_groups) == 1
    assert classifier_groups[0]["lr"] == 5e-4
    assert set(classifier_groups[0]["params"]) == set(model.classifier.parameters())


@pytest.mark.parametrize("tag", [".", "..", " ", "../run", "nested/run"])
def test_run_tag_must_name_one_folder(tag):
    with pytest.raises(ValueError, match="run-tag"):
        validate_run_tag(tag)


def test_cv_checks_test_overlap_in_the_requested_fold(tmp_path, monkeypatch):
    fold_dir = tmp_path / "fold_2"
    fold_dir.mkdir()
    for split, patient_id in [("train", 1), ("val", 2)]:
        pd.DataFrame(
            [
                {
                    "Image Index": f"{split}.png",
                    "Patient ID": patient_id,
                    **dict.fromkeys(DISEASES, 1),
                }
            ]
        ).to_csv(fold_dir / f"{split}.csv", index=False)
    metadata = tmp_path / "metadata.csv"
    metadata.write_text("Image Index,Patient ID\ntest.png,2\n")
    names = tmp_path / "test.txt"
    names.write_text("test.png\n")
    monkeypatch.setattr(train_cv, "SPLIT_DIR", tmp_path)
    monkeypatch.setattr(train_cv, "METADATA_CSV", metadata)
    monkeypatch.setattr(train_cv, "TEST_LIST", names)
    monkeypatch.setattr(
        sys,
        "argv",
        ["train_cv", "--model", "densenet121", "--gamma", "0", "--folds", "2", "--device", "cpu"],
    )
    with pytest.raises(RuntimeError, match="Patient overlap"):
        train_cv.main()


def test_final_epoch_selection_validates_fold_metrics(tmp_path):
    path = tmp_path / "metrics.csv"
    frame = pd.DataFrame(
        {"Model": "densenet121", "Fold": range(1, 6), "Best_Epoch": [4, 5, 5, 6, 5]}
    )
    frame.to_csv(path, index=False)
    assert train_final.derive_final_epochs("densenet121", path) == (4, 5.0)
    with pytest.raises(ValueError, match="model"):
        train_final.derive_final_epochs("efficientnet_b0", path)
    pd.concat([frame, frame.iloc[:1]]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="exactly one"):
        train_final.derive_final_epochs("densenet121", path)
    frame.assign(Best_Epoch=1.5).to_csv(path, index=False)
    with pytest.raises(ValueError, match="positive integers"):
        train_final.derive_final_epochs("densenet121", path)
