"""Decision thresholds for the frozen ensemble."""

import csv
from collections.abc import Sequence
from pathlib import Path


def load_thresholds(
    path: str | Path,
    diseases: Sequence[str],
    model: str = "soft_voting_ensemble",
    criterion: str = "YoudenJ",
) -> dict[str, float]:
    """Return one threshold per disease in the requested order."""
    thresholds = {}
    with open(path, encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["Model"] != model or row["Criterion"] != criterion:
                continue
            disease = row["Disease"]
            threshold = float(row["Threshold"])
            if disease in thresholds or not 0 <= threshold <= 1:
                raise ValueError(
                    f"Duplicate or invalid threshold for {disease} ({model}, {criterion})"
                )
            thresholds[disease] = threshold
    if thresholds.keys() != set(diseases):
        raise ValueError(
            f"Threshold labels differ for {model}, {criterion}: {sorted(thresholds.keys() ^ set(diseases))}"
        )
    return {disease: thresholds[disease] for disease in diseases}
