"""Shared command-line options and configuration for both training modes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from cxr_cad.constants import SUPPORTED_MODELS
from cxr_cad.paths import ROOT

DEFAULT_CONFIG = ROOT / "configs/training.json"
COMMON_OVERRIDES = (
    "batch_size",
    "num_workers",
    "backbone_lr",
    "classifier_lr",
    "weight_decay",
    "device",
)


def add_training_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model", required=True, choices=SUPPORTED_MODELS)
    parser.add_argument("--device", help="e.g. cuda:0, cuda:1, or cpu (default: config value)")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--backbone-lr", type=float)
    parser.add_argument("--classifier-lr", type=float)
    parser.add_argument("--weight-decay", type=float)


def validate_run_tag(run_tag: str) -> None:
    if run_tag.strip() in {"", ".", ".."} or "/" in run_tag or "\\" in run_tag:
        raise ValueError("--run-tag must name a single output folder")


def load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Training config not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def training_settings(
    args: argparse.Namespace, config: dict[str, Any], *, final: bool
) -> dict[str, Any]:
    """Merge CLI overrides with the configuration for the selected training mode."""
    settings = dict(config)
    override_keys = COMMON_OVERRIDES + (
        ("seed",) if final else ("epochs", "patience", "pretrained", "amp")
    )
    for key in override_keys:
        value = getattr(args, key)
        if value is not None:
            settings[key] = value

    if final:
        # Final training requires an explicit --clahe flag, even if enabled in the config.
        settings["use_clahe"] = bool(args.clahe)
        settings["amp"] = bool(settings.get("amp", True)) and not args.no_amp
    elif args.clahe is not None:
        settings["use_clahe"] = args.clahe

    required_keys = [*COMMON_OVERRIDES, "seed", "pin_memory", "pretrained", "amp", "use_clahe"]
    if not final:
        required_keys.extend(["epochs", "patience", "min_delta", "ece_bins"])
    missing_keys = [key for key in required_keys if key not in settings]
    if missing_keys:
        raise KeyError(f"Missing config keys: {missing_keys}")

    if int(settings["batch_size"]) < 1:
        raise ValueError("batch_size must be >= 1")
    if int(settings["num_workers"]) < 0:
        raise ValueError("num_workers must be >= 0")
    if float(settings["backbone_lr"]) <= 0 or float(settings["classifier_lr"]) <= 0:
        raise ValueError("Learning rates must be positive")
    if float(settings["weight_decay"]) < 0:
        raise ValueError("weight_decay must be >= 0")
    if not final:
        for key in ("epochs", "patience", "ece_bins"):
            if settings[key] < 1:
                raise ValueError(f"{key} must be >= 1")
    return settings
