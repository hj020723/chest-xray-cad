"""Batched inference for out-of-fold and test predictions."""

from contextlib import nullcontext

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from cxr_cad.constants import NUM_CLASSES


def predict_logits(
    model: torch.nn.Module,
    dataset: Dataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    use_amp: bool,
    *,
    use_tta: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return logits in dataset order for the original and horizontally flipped images.

    Each array has one row per image and one column per disease. The second
    result is None when test-time augmentation is disabled.
    """
    use_cuda = device.type == "cuda"
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=num_workers > 0,
    )
    original_batches = []
    flipped_batches = []
    model.eval()
    with torch.inference_mode():
        for images, _ in loader:
            images = images.to(device, non_blocking=use_cuda)
            with (
                torch.autocast("cuda", dtype=torch.float16)
                if use_cuda and use_amp
                else nullcontext()
            ):
                logits = model(images)
                flipped_logits = model(torch.flip(images, dims=[3])) if use_tta else None
            original_batches.append(logits.float().cpu().numpy())
            if flipped_logits is not None:
                flipped_batches.append(flipped_logits.float().cpu().numpy())

    def combine_logit_batches(parts: list[np.ndarray]) -> np.ndarray:
        if not parts:
            raise RuntimeError("DataLoader returned no batches.")
        result = np.concatenate(parts, axis=0)
        expected_shape = (len(dataset), NUM_CLASSES)
        if result.shape != expected_shape:
            raise RuntimeError(
                f"Unexpected prediction shape {result.shape}; expected {expected_shape}"
            )
        if not np.isfinite(result).all():
            raise ValueError("Non-finite logits")
        return result

    return combine_logit_batches(original_batches), combine_logit_batches(
        flipped_batches
    ) if use_tta else None
