"""Checks for fold assignments, checkpoint provenance, and calibration order."""

import pandas as pd
import pytest

from cxr_cad.calibration.extract_oof import _check_checkpoint_metadata, load_fold_metrics
from cxr_cad.calibration.transforms import load_platt_parameters
from cxr_cad.constants import DISEASES
from cxr_cad.data.manifests import validate_fold_numbers


@pytest.mark.parametrize("extra", [0, 1.5, 6, None])
def test_fold_ids_are_validated_before_conversion(extra):
    with pytest.raises(ValueError, match="fold numbers"):
        validate_fold_numbers(pd.Series([1, 2, 3, 4, 5, extra]))


def test_oof_requires_distinct_checkpoints(tmp_path):
    path = tmp_path / "fold_metrics.csv"
    pd.DataFrame({"Fold": range(1, 6), "Checkpoint": ["same.pth"] * 5}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="distinct checkpoint"):
        load_fold_metrics(path)


def test_oof_rejects_checkpoint_from_another_fold():
    with pytest.raises(ValueError, match="checkpoint fold"):
        _check_checkpoint_metadata({"fold": 2}, "densenet121", 1)


def test_platt_rows_follow_classifier_order(tmp_path):
    path = tmp_path / "parameters.csv"
    rows = pd.DataFrame({"Disease": DISEASES, "Slope": 1, "Intercept": range(len(DISEASES))})
    rows.iloc[::-1].to_csv(path, index=False)
    parameters = load_platt_parameters(path)
    assert list(parameters) == DISEASES
    assert parameters[DISEASES[0]] == (1.0, 0.0)
    rows.loc[0, "Slope"] = 0
    rows.to_csv(path, index=False)
    with pytest.raises(ValueError, match="positive slopes"):
        load_platt_parameters(path)
