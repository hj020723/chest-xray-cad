"""Measure brightness across NIH images and flag Train/Val extremes for review."""

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from cxr_cad.data.manifests import IMAGE_DIR, TEST_LIST, TRAIN_VAL_LIST, load_image_list
from cxr_cad.data.manifests import METADATA_CSV as CSV_PATH
from cxr_cad.paths import ROOT

REPORT_DIR = ROOT / "reports" / "brightness"


def get_histogram_quantile(histogram, quantile, offset=0):
    """Return the nearest-rank quantile with the first bin at the given offset."""
    cumulative = np.cumsum(histogram)
    target = max(1, int(np.ceil(histogram.sum() * quantile)))

    return int(np.searchsorted(cumulative, target) + offset)


def calculate_brightness(image_path):
    """Summarize grayscale intensities across the image and above the background cutoff."""
    with Image.open(image_path) as image:
        pixels = np.asarray(image.convert("L"), dtype=np.uint8)

    histogram = np.bincount(pixels.ravel(), minlength=256)
    pixel_count = pixels.size
    intensity_values = np.arange(256)
    mean = (intensity_values @ histogram) / pixel_count
    variance = (((intensity_values - mean) ** 2) @ histogram) / pixel_count

    # Treat intensities 0 through 5 as background.
    nonblack_histogram = histogram[6:]
    nonblack_count = nonblack_histogram.sum()
    if nonblack_count:
        nonblack_mean = (intensity_values[6:] @ nonblack_histogram) / nonblack_count
        nonblack_p50 = get_histogram_quantile(nonblack_histogram, 0.50, offset=6)
    else:
        nonblack_mean = 0.0
        nonblack_p50 = 0

    return {
        "Mean": float(mean),
        "Std": float(np.sqrt(variance)),
        "P01": get_histogram_quantile(histogram, 0.01),
        "P50": get_histogram_quantile(histogram, 0.50),
        "P99": get_histogram_quantile(histogram, 0.99),
        "Dark_Ratio": float(histogram[:6].sum() / pixel_count),
        "Bright_Ratio": float(histogram[250:].sum() / pixel_count),
        "Nonblack_Mean": float(nonblack_mean),
        "Nonblack_P50": int(nonblack_p50),
    }


def main():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading metadata...")

    metadata = pd.read_csv(CSV_PATH, usecols=["Image Index", "Patient ID"])

    metadata["Patient ID"] = metadata["Patient ID"].astype(str)

    train_val_images = set(load_image_list(TRAIN_VAL_LIST))
    test_images = set(load_image_list(TEST_LIST))

    def find_official_split(filename):

        if filename in train_val_images:
            return "Train_Val"

        if filename in test_images:
            return "Test"

        raise ValueError(f"Image missing from official split lists: {filename}")

    metadata["Split"] = metadata["Image Index"].apply(find_official_split)

    records = []

    print("\nCalculating brightness statistics...")

    for filename, patient_id, split in tqdm(
        metadata[["Image Index", "Patient ID", "Split"]].itertuples(index=False, name=None),
        total=len(metadata),
        desc="Brightness check",
    ):
        image_path = IMAGE_DIR / filename

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        image_stats = calculate_brightness(image_path)

        records.append(
            {
                "Image Index": filename,
                "Patient ID": patient_id,
                "Split": split,
                **image_stats,
            }
        )

    brightness_stats = pd.DataFrame(records)

    stats_path = REPORT_DIR / "brightness_stats.csv"

    brightness_stats.to_csv(stats_path, index=False)

    print(f"\nSaved: {stats_path}")

    metric_columns = brightness_stats.columns.drop(["Image Index", "Patient ID", "Split"])
    quantiles = [
        0.00,
        0.01,
        0.05,
        0.50,
        0.95,
        0.99,
        1.00,
    ]

    for split_name in ["Train_Val", "Test"]:
        split_stats = brightness_stats[brightness_stats["Split"] == split_name]

        print(f"\n========== {split_name} ==========")

        print(f"Images: {len(split_stats):,}")

        summary = split_stats[metric_columns].quantile(quantiles)

        print(summary.round(4).to_string())

    train_val = brightness_stats[brightness_stats["Split"] == "Train_Val"]

    extreme_images = pd.concat(
        [
            train_val.nsmallest(30, "Nonblack_Mean"),
            train_val.nlargest(30, "Nonblack_Mean"),
            train_val.nlargest(30, "Bright_Ratio"),
        ]
    ).drop_duplicates(subset=["Image Index"])

    extremes_path = REPORT_DIR / "brightness_extremes_trainval.csv"

    extreme_images.to_csv(extremes_path, index=False)

    print(f"\nSaved extreme examples: {extremes_path}")

    print("\nBrightness analysis completed.")
    print("No images were removed.")


if __name__ == "__main__":
    main()
