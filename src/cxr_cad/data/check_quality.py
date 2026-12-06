"""Check NIH metadata, official split membership, and image integrity."""

from collections import Counter

import pandas as pd
from PIL import Image
from tqdm import tqdm

from cxr_cad.constants import DISEASES
from cxr_cad.data.manifests import (
    IMAGE_DIR,
    TEST_LIST,
    TRAIN_VAL_LIST,
    add_binary_labels,
    load_image_list,
)
from cxr_cad.data.manifests import METADATA_CSV as CSV_PATH
from cxr_cad.paths import ROOT

REPORT_DIR = ROOT / "reports" / "data_quality"

EXPECTED_IMAGE_SIZE = (224, 224)
VALID_LABELS = set(DISEASES) | {"No Finding"}

issues = []


def add_issue(severity, category, filename, detail):
    issues.append(
        {
            "Severity": severity,
            "Category": category,
            "Filename": filename,
            "Detail": detail,
        }
    )


def check_required_files():
    required_paths = [
        IMAGE_DIR,
        CSV_PATH,
        TRAIN_VAL_LIST,
        TEST_LIST,
    ]

    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(f"Required path does not exist: {path}")


def check_metadata():
    """Load metadata, validate required fields, and derive binary labels."""
    print("\n[1/4] Checking metadata...")

    metadata = pd.read_csv(CSV_PATH)

    required_columns = [
        "Image Index",
        "Finding Labels",
        "Patient ID",
    ]

    for column in required_columns:
        if column not in metadata.columns:
            raise ValueError(f"Missing CSV column: {column}")

    metadata = metadata[required_columns].copy()

    for column in required_columns:
        missing_count = metadata[column].isna().sum()

        if missing_count > 0:
            add_issue(
                "ERROR",
                "Missing metadata",
                "",
                f"{column}: {missing_count} missing values",
            )

    metadata["Image Index"] = metadata["Image Index"].fillna("").astype(str).str.strip()

    metadata["Finding Labels"] = metadata["Finding Labels"].fillna("").astype(str).str.strip()

    metadata["Patient ID"] = metadata["Patient ID"].astype("string")

    duplicate_count = metadata["Image Index"].duplicated().sum()

    if duplicate_count > 0:
        add_issue(
            "ERROR",
            "Duplicate metadata",
            "",
            f"{duplicate_count} duplicated image records",
        )

    for filename, label_string, _ in metadata.itertuples(index=False, name=None):
        labels = [label.strip() for label in label_string.split("|") if label.strip()]

        unknown_labels = set(labels) - VALID_LABELS

        if not labels:
            add_issue(
                "ERROR",
                "Empty label",
                filename,
                "No disease label was found.",
            )

        if unknown_labels:
            add_issue(
                "ERROR",
                "Unknown label",
                filename,
                f"Unknown labels: {unknown_labels}",
            )

        if "No Finding" in labels and labels != ["No Finding"]:
            add_issue(
                "ERROR",
                "Invalid No Finding label",
                filename,
                f"Unexpected label combination: {labels}",
            )

        if len(labels) != len(set(labels)):
            add_issue(
                "WARNING",
                "Duplicate label",
                filename,
                f"Repeated labels: {labels}",
            )

    add_binary_labels(metadata)

    print(f"Metadata records: {len(metadata):,}")
    print(f"Unique patients: {metadata['Patient ID'].nunique():,}")

    print("\nDisease positive counts:")

    for disease in DISEASES:
        print(f"  {disease:22s}: {metadata[disease].sum():,}")

    return metadata


def check_official_splits(df):
    """Report duplicates, overlapping images, and gaps in metadata coverage."""
    print("\n[2/4] Checking official train/test splits...")

    train_val_entries = load_image_list(TRAIN_VAL_LIST)
    test_entries = load_image_list(TEST_LIST)

    train_val_images = set(train_val_entries)
    test_images = set(test_entries)

    metadata_images = set(df["Image Index"])

    for entries, images, path in (
        (train_val_entries, train_val_images, TRAIN_VAL_LIST),
        (test_entries, test_images, TEST_LIST),
    ):
        if len(entries) != len(images):
            add_issue(
                "ERROR", "Duplicate split entries", "", f"Duplicate entries found in {path.name}"
            )

    overlap = train_val_images & test_images

    if overlap:
        add_issue(
            "ERROR",
            "Split overlap",
            "",
            f"{len(overlap)} images overlap between train_val and test",
        )

    for split, images in (("train_val", train_val_images), ("test", test_images)):
        missing = images - metadata_images
        if missing:
            add_issue(
                "ERROR",
                "Missing metadata images",
                "",
                f"{len(missing)} {split} images missing from CSV",
            )

    listed_images = train_val_images | test_images
    missing_from_lists = metadata_images - listed_images

    if missing_from_lists:
        add_issue(
            "ERROR",
            "Missing split entries",
            "",
            f"{len(missing_from_lists)} metadata images are not in official lists",
        )

    print(f"Train/Validation images: {len(train_val_images):,}")
    print(f"Test images:             {len(test_images):,}")
    print(f"Total listed images:     {len(listed_images):,}")

    return train_val_images, test_images


def check_images(metadata_images):
    """Check image files against the manifest and return the number found on disk."""
    print("\n[3/4] Checking image files...")

    image_paths = sorted(path for path in IMAGE_DIR.iterdir() if path.is_file())

    disk_images = {path.name for path in image_paths}

    missing_images = metadata_images - disk_images
    extra_images = disk_images - metadata_images

    for filename in missing_images:
        add_issue(
            "ERROR",
            "Missing image",
            filename,
            "Image file does not exist.",
        )

    for filename in extra_images:
        add_issue(
            "WARNING",
            "Extra image",
            filename,
            "Image exists but is not listed in metadata.",
        )

    print(f"Image files found: {len(image_paths):,}")

    size_counts = Counter()
    mode_counts = Counter()
    format_counts = Counter()

    for path in tqdm(image_paths, desc="Validating images"):
        try:
            with Image.open(path) as image:
                # Pillow defers decoding until pixel data is requested.
                image.load()

                size = image.size
                mode = image.mode
                image_format = image.format

                size_counts[size] += 1
                mode_counts[mode] += 1
                format_counts[image_format] += 1

                if size != EXPECTED_IMAGE_SIZE:
                    add_issue(
                        "WARNING",
                        "Unexpected image size",
                        path.name,
                        f"Expected {EXPECTED_IMAGE_SIZE}, got {size}",
                    )

                if image_format != "PNG":
                    add_issue(
                        "WARNING",
                        "Unexpected image format",
                        path.name,
                        f"Expected PNG, got {image_format}",
                    )

                extrema = image.getextrema()

                if isinstance(extrema[0], tuple):
                    channel_extrema = extrema
                else:
                    channel_extrema = [extrema]

                min_value = min(channel[0] for channel in channel_extrema)

                max_value = max(channel[1] for channel in channel_extrema)

                if max_value == 0:
                    add_issue(
                        "WARNING",
                        "All-black image",
                        path.name,
                        "All pixel values are zero.",
                    )

                elif all(low == high for low, high in channel_extrema):
                    add_issue(
                        "WARNING",
                        "Constant image",
                        path.name,
                        f"All pixels have the same value: {min_value}",
                    )

        except Exception as e:
            add_issue(
                "ERROR",
                "Corrupted image",
                path.name,
                str(e),
            )

    for attribute, counts in (
        ("size", size_counts),
        ("mode", mode_counts),
        ("format", format_counts),
    ):
        print(f"\nImage {attribute} distribution:")
        for value, count in counts.most_common():
            print(f"  {value}: {count:,}")

    return len(image_paths)


def save_report(df, image_count, train_val_count, test_count):
    """Write the summary and issue list, then return the number of errors."""
    print("\n[4/4] Saving quality report...")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    issue_table = pd.DataFrame(issues, columns=["Severity", "Category", "Filename", "Detail"])

    issue_path = REPORT_DIR / "image_issues.csv"
    issue_table.to_csv(issue_path, index=False)

    counts = Counter(issue["Severity"] for issue in issues)
    error_count = counts["ERROR"]
    warning_count = counts["WARNING"]

    status = "PASS" if error_count == 0 else "NEEDS REVIEW"

    report_lines = [
        "========== NIH ChestX-ray14 Data Quality Report ==========",
        "",
        f"Status: {status}",
        "",
        f"Metadata records: {len(df):,}",
        f"Image files: {image_count:,}",
        f"Train/Validation list: {train_val_count:,}",
        f"Test list: {test_count:,}",
        "",
        f"Total errors: {error_count}",
        f"Total warnings: {warning_count}",
        "",
        "Disease positive counts:",
    ]

    for disease in DISEASES:
        report_lines.append(f"{disease}: {df[disease].sum():,}")

    report_lines.extend(
        [
            "",
            "Issue categories:",
        ]
    )

    if issue_table.empty:
        report_lines.append("No issues found.")
    else:
        category_counts = (
            issue_table.groupby(["Severity", "Category"]).size().reset_index(name="Count")
        )

        for row in category_counts.itertuples(index=False):
            report_lines.append(f"{row.Severity} | {row.Category}: {row.Count}")

    report_text = "\n".join(report_lines)

    report_path = REPORT_DIR / "data_quality_report.txt"
    report_path.write_text(report_text, encoding="utf-8")

    print(report_text)

    print(f"\nSaved report: {report_path}")
    print(f"Saved issues: {issue_path}")

    return error_count


def main():
    """Write the report before exiting with status 1 if any checks failed."""
    issues.clear()
    check_required_files()

    metadata = check_metadata()

    train_val_images, test_images = check_official_splits(metadata)

    image_count = check_images(set(metadata["Image Index"]))

    error_count = save_report(
        metadata,
        image_count,
        len(train_val_images),
        len(test_images),
    )

    if error_count > 0:
        print("\nData quality check finished with errors.")
        raise SystemExit(1)

    print("\nData quality check completed successfully!")


if __name__ == "__main__":
    main()
