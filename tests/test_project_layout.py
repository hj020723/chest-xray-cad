"""Check repository paths and disease ordering in published artifacts."""

import csv
import json
from pathlib import Path

from cxr_cad.constants import DISEASES, NUM_CLASSES
from cxr_cad.data.manifests import SPLIT_COLUMNS
from cxr_cad.paths import ROOT, report_path


def test_paths_are_independent_of_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert ROOT == Path(__file__).resolve().parents[1]
    assert (ROOT / "configs/training.json").is_file()
    assert (ROOT / "reports/operating_points/thresholds_oof.csv").is_file()


def test_split_headers_match_model_outputs():
    assert len(set(DISEASES)) == NUM_CLASSES == 14
    assert SPLIT_COLUMNS == ["Image Index", "Patient ID", *DISEASES]
    metadata = json.loads((ROOT / "splits/split_metadata.json").read_text(encoding="utf-8"))
    assert metadata["n_diseases"] == NUM_CLASSES
    for split_name in ("final_trainval", "final_test"):
        path = ROOT / f"splits/{split_name}.csv"
        if path.is_file():
            with path.open(encoding="utf-8-sig", newline="") as stream:
                assert next(csv.reader(stream)) == SPLIT_COLUMNS


def test_report_paths_hide_external_directories(tmp_path):
    assert report_path(ROOT / "configs/training.json") == "configs/training.json"
    assert report_path(tmp_path / "private" / "metrics.csv") == "metrics.csv"


def test_calibration_rows_match_both_classifiers():
    for model_name in ("densenet121", "efficientnet_b0"):
        parameters_path = ROOT / "reports/calibration" / model_name / "platt_parameters.csv"
        with parameters_path.open(encoding="utf-8-sig", newline="") as stream:
            assert [row["Disease"] for row in csv.DictReader(stream)] == DISEASES
