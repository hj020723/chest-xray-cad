"""Regression tests for NIH manifests, preprocessing, and patient splits."""

import sys

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from cxr_cad.constants import DISEASES, IMAGENET_MEAN, IMAGENET_STD
from cxr_cad.data import check_quality, precompute_clahe, prepare_splits
from cxr_cad.data.check_brightness import calculate_brightness
from cxr_cad.data.dataset import CXR14Dataset
from cxr_cad.data.manifests import SPLIT_COLUMNS, load_image_list


def test_split_reader_keeps_duplicates_for_quality_report(tmp_path):
    path = tmp_path / "train.txt"
    path.write_text("  a.png\n\nb.png\na.png\n")
    assert load_image_list(path) == ["a.png", "b.png", "a.png"]
    with pytest.raises(ValueError, match="Duplicate filenames"):
        prepare_splits.read_image_list(path)


def test_manifest_labels_and_grayscale_tensor(tmp_path):
    images = ["a.png", "b.png"]
    frame = pd.DataFrame(
        {
            "Image Index": images,
            "Patient ID": [1, 2],
            "Finding Labels": ["No Finding", "Mass | Nodule"],
        }
    )
    prepare_splits.add_binary_labels(frame)[SPLIT_COLUMNS].to_csv(
        tmp_path / "split.csv", index=False
    )
    for name in images:
        Image.new("LA", (5, 3), (128, 255)).save(tmp_path / name)
    dataset = CXR14Dataset(tmp_path / "split.csv", tmp_path)
    image, labels = dataset[0]
    assert not labels.any()
    assert tuple(image.shape) == (3, 3, 5)
    expected = (128 / 255 - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)
    np.testing.assert_allclose(image[:, 0, 0].numpy(), expected, atol=1e-6)
    assert dataset[1][1].tolist() == [int(disease in {"Mass", "Nodule"}) for disease in DISEASES]


def test_dataset_applies_clahe_lazily_and_reuses_it(tmp_path):
    pixels = np.arange(256, dtype=np.uint8).reshape(16, 16)
    Image.fromarray(pixels).save(tmp_path / "scan.png")
    manifest = tmp_path / "split.csv"
    pd.DataFrame([["scan.png", 1, *([0] * len(DISEASES))]], columns=SPLIT_COLUMNS).to_csv(
        manifest, index=False
    )
    dataset = CXR14Dataset(manifest, tmp_path, use_clahe=True)
    assert dataset.clahe is None
    image, _ = dataset[0]
    clahe = dataset.clahe
    expected = (clahe.apply(pixels) / 255 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
    np.testing.assert_allclose(image[0].numpy(), expected, atol=1e-6)
    dataset[0]
    assert dataset.clahe is clahe


def test_quality_report_is_reset_between_runs(tmp_path, monkeypatch):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    for attribute, name in (
        ("CSV_PATH", "metadata.csv"),
        ("TRAIN_VAL_LIST", "train.txt"),
        ("TEST_LIST", "test.txt"),
        ("IMAGE_DIR", "images"),
        ("REPORT_DIR", "reports"),
    ):
        monkeypatch.setattr(check_quality, attribute, tmp_path / name)
    monkeypatch.setattr(check_quality, "issues", [])
    check_quality.CSV_PATH.write_text("Image Index,Finding Labels,Patient ID\na.png,No Finding,1\n")
    check_quality.TRAIN_VAL_LIST.write_text("a.png\n")
    check_quality.TEST_LIST.write_text("")
    with pytest.raises(SystemExit, match="1"):
        check_quality.main()
    Image.new("L", (224, 224), 0).save(image_dir / "a.png")
    check_quality.main()
    issues = pd.read_csv(check_quality.REPORT_DIR / "image_issues.csv")
    assert issues["Category"].tolist() == ["All-black image"]
    stats = calculate_brightness(image_dir / "a.png")
    assert stats["Nonblack_Mean"] == 0 and stats["Dark_Ratio"] == 1


def test_patient_disjoint_folds(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_splits, "ROOT", tmp_path)
    for attribute, name in (
        ("METADATA_CSV", "metadata.csv"),
        ("TRAIN_VAL_LIST", "train.txt"),
        ("TEST_LIST", "test.txt"),
        ("OUTPUT_SPLIT_DIR", "splits"),
        ("REPORT_DIR", "reports"),
    ):
        monkeypatch.setattr(prepare_splits, attribute, tmp_path / name)
    images = [f"{image_index}.png" for image_index in range(10)]
    prepare_splits.TRAIN_VAL_LIST.write_text("\n".join(images))
    prepare_splits.TEST_LIST.write_text("test.png\n")
    pd.DataFrame(
        {
            "Image Index": images,
            "Patient ID": [image_index // 2 for image_index in range(10)],
            "Finding Labels": ["Mass", "No Finding"] * 5,
        }
    ).to_csv(prepare_splits.METADATA_CSV, index=False)
    prepare_splits.main()
    validation_images = []
    for fold in range(1, 6):
        fold_dir = tmp_path / "splits" / f"fold_{fold}"
        train_df = pd.read_csv(fold_dir / "train.csv")
        val_df = pd.read_csv(fold_dir / "val.csv")
        assert set(train_df["Patient ID"]).isdisjoint(val_df["Patient ID"])
        validation_images.extend(val_df["Image Index"])
    assert sorted(validation_images) == images


def test_quality_counts_match_split_labels_with_spaces(tmp_path, monkeypatch):
    path = tmp_path / "metadata.csv"
    path.write_text("Image Index,Finding Labels,Patient ID\na.png,Mass | Nodule,1\n")
    monkeypatch.setattr(check_quality, "CSV_PATH", path)
    metadata = check_quality.check_metadata()
    assert metadata.loc[0, ["Mass", "Nodule"]].tolist() == [1, 1]


def test_clahe_rejects_input_as_output(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["precompute_clahe", "--input-dir", str(tmp_path), "--output-dir", str(tmp_path)],
    )
    with pytest.raises(ValueError, match="separate"):
        precompute_clahe.main()
