import json

import numpy as np
import pytest

from app import config
from app.calibration import load_platt, load_thresholds, platt_probs, sigmoid, soft_vote


def test_platt_matches_formula():
    logits = np.array([0.0, 2.0])
    probabilities = platt_probs(logits, np.array([0.5, 0.5]), np.array([-1.0, -1.0]))
    assert probabilities[0] == pytest.approx(sigmoid(-1.0))
    assert probabilities[1] == pytest.approx(sigmoid(0.0))


def test_soft_vote_is_mean():
    first_scores, second_scores = np.array([0.2, 0.8]), np.array([0.4, 0.6])
    assert soft_vote([first_scores, second_scores]) == pytest.approx([0.3, 0.7])


def test_load_platt_and_order_check(tmp_path):
    diseases = config.DISEASES
    data = {
        "diseases": diseases,
        "per_disease_platt": {disease: {"slope": 0.5, "intercept": -2.0} for disease in diseases},
    }
    path = tmp_path / "c.json"
    path.write_text(json.dumps(data))
    slopes, intercepts = load_platt(str(path), diseases)
    assert slopes.shape == (14,) and intercepts[0] == -2.0
    data["diseases"] = list(reversed(diseases))
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Disease order mismatch in calibration file"):
        load_platt(str(path), diseases)


def test_load_thresholds_filters_model_and_criterion(tmp_path):
    rows = ["Model,Disease,Criterion,Threshold"]
    for disease in config.DISEASES:
        rows.append(f"soft_voting_ensemble,{disease},YoudenJ,0.1")
        rows.append(f"soft_voting_ensemble,{disease},Sensitivity90,0.05")
        rows.append(f"densenet121,{disease},YoudenJ,0.9")
    path = tmp_path / "t.csv"
    path.write_text("\n".join(rows))
    thresholds = load_thresholds(str(path), config.DISEASES, criterion="Sensitivity90")
    assert set(thresholds) == set(config.DISEASES) and all(
        threshold == 0.05 for threshold in thresholds.values()
    )
    with pytest.raises(ValueError):
        load_thresholds(str(path), config.DISEASES, criterion="Nope")


@pytest.mark.parametrize("extra", ["0.5", "nan", "-0.1", "1.1"])
def test_thresholds_reject_duplicate_or_invalid_values(tmp_path, extra):
    path = tmp_path / "thresholds.csv"
    rows = ["Model,Disease,Criterion,Threshold"]
    if extra == "0.5":
        rows.append("soft_voting_ensemble,Mass,YoudenJ,0.2")
    rows.append(f"soft_voting_ensemble,Mass,YoudenJ,{extra}")
    path.write_text("\n".join(rows))
    with pytest.raises(ValueError, match="invalid threshold"):
        load_thresholds(path, ["Mass"])
