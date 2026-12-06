#!/usr/bin/env python3
"""Apply CLAHE to grayscale NIH images in parallel.

Use a separate output directory for each set of CLAHE parameters.
On restart, existing images are reused if they decode at the source size.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

from cxr_cad.data.manifests import CLAHE_IMAGE_DIR, IMAGE_DIR

DEFAULT_INPUT = IMAGE_DIR
DEFAULT_OUTPUT = CLAHE_IMAGE_DIR
EXPECTED_IMAGES = 112_120
_worker_clahe = None


def _initialize_clahe_worker(clip_limit: float, grid_x: int, grid_y: int) -> None:
    global _worker_clahe
    # The process pool already parallelizes image processing.
    cv2.setNumThreads(1)
    _worker_clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=(grid_x, grid_y),
    )


def _enhance_image(item: tuple[str, str]) -> tuple[str, str]:
    source_name, destination_name = item
    source_path = Path(source_name)
    output_path = Path(destination_name)

    image = cv2.imread(str(source_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return (source_path.name, "ERROR: cannot read source image")

    if output_path.is_file():
        existing_image = cv2.imread(str(output_path), cv2.IMREAD_GRAYSCALE)
        if existing_image is not None and existing_image.shape == image.shape:
            return (source_path.name, "skipped")

    enhanced_image = _worker_clahe.apply(image)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.stem + ".tmp.png")
    write_succeeded = cv2.imwrite(
        str(temporary_path),
        enhanced_image,
        [cv2.IMWRITE_PNG_COMPRESSION, 3],
    )
    if not write_succeeded:
        return (source_path.name, "ERROR: cv2.imwrite failed")
    os.replace(temporary_path, output_path)
    return (source_path.name, "created")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--clip-limit", type=float, default=2.0)
    parser.add_argument("--grid-x", type=int, default=8)
    parser.add_argument("--grid-y", type=int, default=8)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--expected-count", type=int, default=EXPECTED_IMAGES)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if output_dir == input_dir:
        raise ValueError("CLAHE output must be separate from the source directory")
    if args.expected_count < 1:
        raise ValueError("expected-count must be positive")
    if args.clip_limit <= 0 or args.grid_x < 1 or args.grid_y < 1:
        raise ValueError("clip-limit and CLAHE grid dimensions must be positive")
    if args.workers < 1:
        raise ValueError("workers must be >= 1")

    sources = sorted(input_dir.glob("*.png"))
    if len(sources) != args.expected_count:
        raise RuntimeError(
            f"Expected {args.expected_count:,} PNG files, found {len(sources):,} in {input_dir}. "
            "Check the input directory before proceeding."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "clahe_manifest.json"
    settings = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "num_images": len(sources),
        "clip_limit": args.clip_limit,
        "tile_grid_size": [args.grid_x, args.grid_y],
        "input_mode": "grayscale",
        "output_format": "PNG grayscale",
    }
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key in ("input_dir", "output_dir", "num_images", "clip_limit", "tile_grid_size"):
            if previous.get(key) != settings.get(key):
                raise RuntimeError(
                    f"Existing manifest setting '{key}' differs. Do not mix CLAHE settings; "
                    "choose a new output directory or inspect it first."
                )

    print("=" * 72)
    print("NIH ChestX-ray14 CLAHE precomputation")
    print("=" * 72)
    print(f"Input:       {input_dir}")
    print(f"Output:      {output_dir}")
    print(f"Images:      {len(sources):,}")
    print(f"CLAHE:       clipLimit={args.clip_limit}, grid=({args.grid_x}, {args.grid_y})")
    print(f"Workers:     {args.workers}")

    jobs: Iterable[tuple[str, str]] = (
        (str(source_path), str(output_dir / source_path.name)) for source_path in sources
    )
    created = skipped = 0
    errors: list[tuple[str, str]] = []
    start = time.time()
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_initialize_clahe_worker,
        initargs=(args.clip_limit, args.grid_x, args.grid_y),
    ) as executor:
        for processed_count, (name, status) in enumerate(
            executor.map(_enhance_image, jobs, chunksize=32), start=1
        ):
            if status == "created":
                created += 1
            elif status == "skipped":
                skipped += 1
            else:
                errors.append((name, status))
            if processed_count % 2000 == 0 or processed_count == len(sources):
                elapsed = time.time() - start
                print(
                    f"Progress: {processed_count:,}/{len(sources):,} | created={created:,} "
                    f"skipped={skipped:,} errors={len(errors):,} | elapsed={elapsed / 60:.1f} min",
                    flush=True,
                )

    if errors:
        error_path = output_dir / "clahe_errors.csv"
        with error_path.open("w", newline="", encoding="utf-8") as error_file:
            writer = csv.writer(error_file)
            writer.writerow(["Image Index", "Error"])
            writer.writerows(errors)
        print(f"ERROR: {len(errors)} image(s) failed. See {error_path}", file=sys.stderr)
        return 1

    outputs = list(output_dir.glob("*.png"))
    if len(outputs) != len(sources):
        raise RuntimeError(
            f"Output count mismatch: {len(outputs):,} outputs for {len(sources):,} inputs"
        )

    sample_names = [sources[0].name, sources[len(sources) // 2].name, sources[-1].name]
    for name in sample_names:
        image = cv2.imread(str(output_dir / name), cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != (224, 224):
            raise RuntimeError(
                f"Output verification failed for {name}: {None if image is None else image.shape}"
            )

    manifest = {
        **settings,
        "completed": True,
        "created": created,
        "skipped_existing_valid": skipped,
        "errors": 0,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print("\nCLAHE precomputation completed successfully.")
    print(f"Output images: {len(outputs):,}")
    print(f"Created now:   {created:,}")
    print(f"Skipped valid: {skipped:,}")
    print(f"Manifest:      {manifest_path}")
    print(f"Elapsed:       {(time.time() - start) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
