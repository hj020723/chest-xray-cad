"""Shared data loading, optimization, and training loops."""

from __future__ import annotations

import random
from contextlib import nullcontext
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from cxr_cad.constants import DISEASES
from cxr_cad.data.dataset import CXR14Dataset
from cxr_cad.models.backbones import build_model, get_parameter_groups
from cxr_cad.training.losses import FocalLossWithLogits


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(device_setting: str) -> torch.device:
    if device_setting == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_setting)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
        device_index = device.index if device.index is not None else 0
        if device_index >= torch.cuda.device_count():
            raise RuntimeError(
                f"Requested {device}, but only {torch.cuda.device_count()} CUDA device(s) are visible"
            )
    return device


def calculate_pos_weight(
    train_df: pd.DataFrame, *, dtype: type = np.float32
) -> tuple[torch.Tensor, pd.DataFrame]:
    """Return class weights and a per-disease prevalence report.

    Compute negative-to-positive ratios on the training partition only.
    The report uses dtype, while the loss always receives float32 weights.
    """
    labels = train_df[DISEASES].to_numpy(dtype=dtype)
    positive_counts = labels.sum(axis=0)
    negative_counts = labels.shape[0] - positive_counts
    if (positive_counts <= 0).any():
        missing_diseases = [
            DISEASES[class_index] for class_index, count in enumerate(positive_counts) if count <= 0
        ]
        raise ValueError(
            f"Cannot calculate pos_weight; no positive samples for: {missing_diseases}"
        )

    pos_weight = negative_counts / positive_counts
    report = pd.DataFrame(
        {
            "Disease": DISEASES,
            "Positive_Count": positive_counts.astype(int),
            "Negative_Count": negative_counts.astype(int),
            "Prevalence": positive_counts / labels.shape[0],
            "pos_weight": pos_weight,
        }
    )
    return torch.tensor(pos_weight, dtype=torch.float32), report


def make_loader(
    csv_path: Path, image_dir: Path, settings: dict[str, Any], *, shuffle: bool
) -> DataLoader:
    # CLAHE runs read preprocessed images. Applying it here would enhance them twice.
    dataset = CXR14Dataset(
        csv_path=csv_path,
        image_dir=image_dir,
        use_clahe=False,
    )
    return DataLoader(
        dataset,
        batch_size=int(settings["batch_size"]),
        shuffle=shuffle,
        num_workers=int(settings["num_workers"]),
        pin_memory=bool(settings["pin_memory"]) and torch.cuda.is_available(),
        persistent_workers=int(settings["num_workers"]) > 0,
        drop_last=False,
    )


class TrainingComponents(NamedTuple):
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.CosineAnnealingLR
    criterion: FocalLossWithLogits
    scaler: torch.amp.GradScaler


def build_training_components(
    model_name: str,
    settings: dict[str, Any],
    device: torch.device,
    *,
    gamma: float,
    epochs: int,
    pos_weight: torch.Tensor,
    use_amp: bool,
) -> TrainingComponents:
    model = build_model(
        model_name,
        num_classes=len(DISEASES),
        pretrained=bool(settings["pretrained"]),
    ).to(device)
    parameter_groups = get_parameter_groups(
        model,
        backbone_lr=float(settings["backbone_lr"]),
        classifier_lr=float(settings["classifier_lr"]),
    )
    optimizer = torch.optim.AdamW(
        parameter_groups,
        weight_decay=float(settings["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=0.0,
    )
    criterion = FocalLossWithLogits(
        gamma=gamma,
        pos_weight=pos_weight.to(device),
        reduction="mean",
    ).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    return TrainingComponents(model, optimizer, scheduler, criterion, scaler)


def autocast_context(use_amp: bool):
    return torch.autocast(device_type="cuda", dtype=torch.float16) if use_amp else nullcontext()


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: FocalLossWithLogits,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    max_batches: int = 0,
) -> tuple[float, int]:
    """Return the sample-weighted mean loss and number of batches processed."""
    model.train()
    total_loss = 0.0
    total_examples = 0
    optimizer_steps = 0

    for batch_index, (images, labels) in enumerate(loader):
        if max_batches > 0 and batch_index >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with autocast_context(use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at batch {batch_index}")

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = int(images.size(0))
        total_loss += float(loss.detach().item()) * batch_size
        total_examples += batch_size
        optimizer_steps += 1

    if total_examples == 0:
        raise RuntimeError("No training batches were processed")
    return total_loss / total_examples, optimizer_steps
