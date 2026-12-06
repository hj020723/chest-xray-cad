"""Compare raw, temperature-scaled, and Platt-calibrated NIH ensemble probabilities."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cxr_cad.constants import DISEASES
from cxr_cad.evaluation.metrics import DEFAULT_ECE_BINS, bin_indices
from cxr_cad.paths import ROOT

METHODS = ("raw", "temperature", "platt")


def plot(csv, output):
    """Write reliability curves and bin counts for the full NIH test split."""
    n_bins = DEFAULT_ECE_BINS
    probability_columns = [
        f"soft_voting_ensemble_{calibration_method}_{label}"
        for calibration_method in METHODS
        for label in DISEASES
    ]
    predictions = pd.read_csv(csv, usecols=["Image Index", *DISEASES, *probability_columns])
    test_images = pd.read_csv(ROOT / "splits/final_test.csv", usecols=["Image Index"])
    if predictions["Image Index"].duplicated().any() or set(predictions["Image Index"]) != set(
        test_images["Image Index"]
    ):
        raise ValueError("Expected the full official NIH Test split")
    fig, axes = plt.subplots(4, 4, figsize=(14, 13), sharex=True, sharey=True)
    records = []
    for disease, ax in zip(DISEASES, axes.flat, strict=False):
        labels = predictions[disease].to_numpy()
        if not np.isin(labels, [0, 1]).all():
            raise ValueError(f"Invalid labels for {disease}")
        ax.plot([0, 1], [0, 1], ":", color="gray")
        for method in METHODS:
            probabilities = predictions[f"soft_voting_ensemble_{method}_{disease}"].to_numpy()
            if not ((probabilities >= 0) & (probabilities <= 1)).all():
                raise ValueError(f"Invalid probabilities for {disease}")
            bin_ids = bin_indices(probabilities, n_bins)
            bin_counts = np.bincount(bin_ids, minlength=n_bins)
            mean_probability, positive_fraction = [
                np.bincount(bin_ids, weights=values, minlength=n_bins)
                / np.where(bin_counts, bin_counts, np.nan)
                for values in (probabilities, labels)
            ]
            ax.plot(mean_probability, positive_fraction, ".-", lw=1, label=method)
            for bin_index in range(n_bins):
                records.append(
                    (
                        disease,
                        method,
                        bin_index / n_bins,
                        (bin_index + 1) / n_bins,
                        bin_counts[bin_index],
                        mean_probability[bin_index],
                        positive_fraction[bin_index],
                    )
                )
        ax.set_title(disease)
        ax.set(xlim=(0, 1), ylim=(0, 1))
    for ax in axes.flat[len(DISEASES) :]:
        ax.set_visible(False)
    fig.legend(
        *axes.flat[0].get_legend_handles_labels(), loc="lower right", bbox_to_anchor=(0.88, 0.13)
    )
    fig.supxlabel("Mean predicted probability")
    fig.supylabel("Observed positive fraction")
    fig.suptitle(f"NIH Test | Disease-wise ensemble reliability | {n_bins} equal-width bins")
    fig.tight_layout()
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "reliability.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(
        records, columns=["Disease", "Method", "Lower", "Upper", "N", "Predicted", "Observed"]
    ).to_csv(output / "reliability_bins.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv", type=Path, default=ROOT / "data/test_predictions_with_metadata.csv"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "reports/validation")
    args = parser.parse_args()
    plot(args.csv, args.output)
