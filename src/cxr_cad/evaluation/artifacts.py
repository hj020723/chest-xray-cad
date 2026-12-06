"""Column names and file paths for Platt-calibrated predictions."""

from pathlib import Path

from cxr_cad.constants import DISEASES, SUPPORTED_MODELS
from cxr_cad.paths import ROOT

ENSEMBLE = "soft_voting_ensemble"
MODELS = [*SUPPORTED_MODELS, ENSEMBLE]
CRITERIA = ("YoudenJ", "Sensitivity90", "Specificity90")
DEFAULT_PREDICTIONS = ROOT / "reports/test_evaluation/test_predictions_public.csv.gz"


def prediction_path(requested: Path) -> Path:
    """Fall back to the local CSV only when the default public export is missing."""
    if requested == DEFAULT_PREDICTIONS and not requested.is_file():
        local_predictions = requested.with_name("test_predictions.csv")
        if local_predictions.is_file():
            return local_predictions
    return requested


def platt_columns(model: str) -> list[str]:
    return [f"{model}_platt_{disease}" for disease in DISEASES]
