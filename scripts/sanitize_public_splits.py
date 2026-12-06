#!/usr/bin/env python3
"""Reduce local split tables to the columns required for training.

The output retains linkable patient and image IDs. Keep it out of Git.
With --apply, the original tables are backed up before replacement.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from cxr_cad.constants import DISEASES  # noqa: E402
from cxr_cad.data.manifests import N_SPLITS  # noqa: E402
from cxr_cad.data.manifests import SPLIT_COLUMNS as REQUIRED_COLUMNS  # noqa: E402

SPLIT_DIR = PROJECT_DIR / "splits"
BACKUP_DIR = PROJECT_DIR / "archive" / "full_metadata_splits"


def target_files() -> list[Path]:
    paths = [SPLIT_DIR / "final_trainval.csv", SPLIT_DIR / "final_test.csv"]
    for fold in range(1, N_SPLITS + 1):
        paths.extend(
            [
                SPLIT_DIR / f"fold_{fold}" / "train.csv",
                SPLIT_DIR / f"fold_{fold}" / "val.csv",
            ]
        )
    return [path for path in paths if path.is_file()]


def validate_frame(path: Path, frame: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"{path}: missing required columns: {missing}")
    if frame["Image Index"].isna().any() or frame["Patient ID"].isna().any():
        raise ValueError(f"{path}: missing Image Index or Patient ID")
    if frame["Image Index"].duplicated().any():
        raise ValueError(f"{path}: duplicate Image Index")
    if not frame[DISEASES].isin([0, 1]).all().all():
        raise ValueError(f"{path}: disease labels must be binary 0/1")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--apply", action="store_true", help="Back up and rewrite manifests")
    mode.add_argument("--dry-run", action="store_true", help="Validate and list planned changes")
    args = parser.parse_args()

    paths = target_files()
    if not paths:
        raise FileNotFoundError(f"No split CSVs found under {SPLIT_DIR}")

    print(f"Required columns ({len(REQUIRED_COLUMNS)}): {REQUIRED_COLUMNS}")
    for path in paths:
        frame = pd.read_csv(
            path,
            dtype={"Image Index": "string", "Patient ID": "string"},
        )
        validate_frame(path, frame)
        has_only_required_columns = frame.columns.tolist() == REQUIRED_COLUMNS
        print(
            f"{path.relative_to(PROJECT_DIR)}: rows={len(frame):,}, "
            f"columns={len(frame.columns)} -> {len(REQUIRED_COLUMNS)}, "
            f"{'already minimal' if has_only_required_columns else 'would slim'}"
        )
        if not args.apply or has_only_required_columns:
            continue

        relative_path = path.relative_to(SPLIT_DIR)
        backup_path = BACKUP_DIR / relative_path
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        if backup_path.exists():
            raise FileExistsError(f"Backup already exists; refusing to overwrite it: {backup_path}")
        shutil.copy2(path, backup_path)

        temp_path = path.with_suffix(path.suffix + ".tmp")
        frame[REQUIRED_COLUMNS].to_csv(temp_path, index=False)
        saved_frame = pd.read_csv(
            temp_path,
            dtype={"Image Index": "string", "Patient ID": "string"},
        )
        validate_frame(temp_path, saved_frame)
        if len(saved_frame) != len(frame) or saved_frame.columns.tolist() != REQUIRED_COLUMNS:
            temp_path.unlink(missing_ok=True)
            raise RuntimeError(f"Read-back validation failed: {path}")
        temp_path.replace(path)
        print(f"  backed up -> {backup_path.relative_to(PROJECT_DIR)}")

    print("\nDry run complete." if args.dry_run else "\nManifest sanitization complete.")


if __name__ == "__main__":
    main()
