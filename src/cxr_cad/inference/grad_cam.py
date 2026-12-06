"""DenseNet Grad-CAM and heatmap rendering."""

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional


def last_conv(model: nn.Module) -> nn.Conv2d:
    return next(
        layer for layer in reversed(list(model.features.modules())) if isinstance(layer, nn.Conv2d)
    )


def normalized_cam(features: torch.Tensor, gradient: torch.Tensor) -> np.ndarray:
    """Return a heatmap scaled to [0, 1] for the first image in the batch."""
    weights = gradient.mean((2, 3), keepdim=True)
    cam = (weights * features).sum(1).relu().detach()[0].cpu().numpy()
    return cam / max(float(cam.max()), 1e-12)


def overlay(image: Image.Image, cam: np.ndarray) -> Image.Image:
    heatmap = Image.fromarray(np.uint8(255 * cam)).resize(image.size, Image.Resampling.BILINEAR)
    return Image.composite(
        Image.new("RGB", image.size, "red"),
        image.convert("RGB"),
        heatmap.point(lambda value: int(value * 0.6)),
    )


def full_cam(model: nn.Module, layer: nn.Conv2d, x: torch.Tensor, index: int) -> np.ndarray:
    """Compute Grad-CAM for one disease while the caller holds the model lock."""
    activations = []
    hook = layer.register_forward_hook(lambda module, args, output: activations.append(output))
    try:
        score = model(x)[0, index]
        (gradient,) = torch.autograd.grad(score, activations[0])
        return normalized_cam(activations[0], gradient)
    finally:
        hook.remove()


def classifier_tail(model: nn.Module, features: torch.Tensor) -> torch.Tensor:
    """Compute logits from the final dense block without rerunning the backbone."""
    activated_features = torch.relu(model.features[-1](features))
    return model.classifier(functional.adaptive_avg_pool2d(activated_features, 1).flatten(1))[0]
