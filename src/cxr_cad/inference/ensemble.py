"""NIH ensemble inference and disease-specific Grad-CAM overlays."""

import base64
import io
import threading
from typing import NamedTuple

import torch
from PIL import Image
from torch import nn
from torchvision.transforms import functional as image_transforms

from cxr_cad.calibration.transforms import load_platt_parameters
from cxr_cad.constants import DISEASES, IMAGENET_MEAN, IMAGENET_STD, SUPPORTED_MODELS
from cxr_cad.inference import grad_cam
from cxr_cad.inference.thresholds import load_thresholds
from cxr_cad.models.backbones import build_model
from cxr_cad.paths import ROOT


def image_tensor(image: Image.Image) -> torch.Tensor:
    """Return an ImageNet-normalized RGB tensor from a 224 × 224 grayscale view."""
    rgb_image = image.convert("L").resize((224, 224), Image.Resampling.BILINEAR).convert("RGB")
    return image_transforms.normalize(
        image_transforms.to_tensor(rgb_image), IMAGENET_MEAN, IMAGENET_STD
    )


class Member(NamedTuple):
    model: nn.Module
    slope: torch.Tensor
    intercept: torch.Tensor

    def calibrate(self, logits: torch.Tensor) -> torch.Tensor:
        return (logits * self.slope + self.intercept).sigmoid()


def _load_ensemble_member(model_name: str, device: torch.device) -> Member:
    checkpoint_path = ROOT / "checkpoints/final" / model_name / "gamma_0/final_off/final_model.pth"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (
        checkpoint["diseases"] != DISEASES
        or checkpoint["model_name"] != model_name
        or checkpoint["use_clahe"]
    ):
        raise ValueError(f"Incompatible checkpoint {checkpoint_path}")
    model = build_model(model_name, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    parameters = load_platt_parameters(
        ROOT / "reports/calibration" / model_name / "platt_parameters.csv"
    )
    slope, intercept = torch.tensor(list(parameters.values()), dtype=torch.float32, device=device).T
    return Member(model.eval().to(device), slope, intercept)


class FrozenEnsemble:
    """Average calibrated model probabilities and explain findings with DenseNet."""

    def __init__(self, device="cpu"):
        self.device = torch.device(device)
        self.lock = threading.RLock()
        self.members = [
            _load_ensemble_member(model_name, self.device) for model_name in SUPPORTED_MODELS
        ]
        self.cam_layer = grad_cam.last_conv(self.members[0].model)

    @torch.inference_mode()
    def predict(self, batch: torch.Tensor) -> torch.Tensor:
        """Return a CPU tensor of probabilities in disease order for each image."""
        with self.lock:
            image_batch = batch.to(self.device)
            probabilities = [member.calibrate(member.model(image_batch)) for member in self.members]
            return torch.stack(probabilities).mean(0).cpu()

    def _predict_with_fast_cam(self, image_batch):
        """Reuse the final dense block to compute Grad-CAM for the top finding."""
        densenet, efficientnet = self.members
        with self.lock:
            with torch.no_grad():
                block_features = densenet.model.features[:-1](image_batch)
                efficientnet_probabilities = efficientnet.calibrate(
                    efficientnet.model(image_batch)[0]
                )
            block_features.requires_grad_(True)
            densenet_logits = grad_cam.classifier_tail(densenet.model, block_features)
            probabilities = (
                torch.stack(
                    [densenet.calibrate(densenet_logits.detach()), efficientnet_probabilities]
                )
                .mean(0)
                .cpu()
            )
            (gradient,) = torch.autograd.grad(
                densenet_logits[int(probabilities.argmax())], block_features
            )
        # DenseNet appends the output channels of the last convolution to the block output.
        cam_channels = self.cam_layer.out_channels
        return probabilities, grad_cam.normalized_cam(
            block_features[:, -cam_channels:], gradient[:, -cam_channels:]
        )

    def predict_with_overlay(self, image, view, *, fast=True):
        """Score the original image and overlay the top finding on the supplied view."""
        scores, overlay, _ = self.predict_with_cam(image, view, fast=fast)
        return scores, overlay

    @torch.inference_mode(False)
    @torch.enable_grad()
    def predict_with_cam(self, image, view, *, fast=True):
        """Return the native activation grid used to render the overlay in the same pass."""
        image_batch = image_tensor(image).unsqueeze(0).to(self.device)
        if fast:
            probabilities, cam = self._predict_with_fast_cam(image_batch)
        else:
            probabilities = self.predict(image_batch)[0]
            cam = self._compute_grad_cam(image_batch, int(probabilities.argmax()))
        return probabilities, grad_cam.overlay(view, cam), cam

    def _compute_grad_cam(self, image_batch, disease_index):
        with self.lock:
            return grad_cam.full_cam(
                self.members[0].model, self.cam_layer, image_batch.to(self.device), disease_index
            )

    @torch.inference_mode(False)
    @torch.enable_grad()
    def explain(self, image, disease=None):
        """Return the score and Base64 PNG for a named disease or the top prediction."""
        image_batch = image_tensor(image).unsqueeze(0)
        probabilities = self.predict(image_batch)[0]
        disease_index = (
            DISEASES.index(disease) if disease is not None else int(probabilities.argmax())
        )
        return self._build_explanation(image, image_batch, probabilities, disease_index)

    @torch.inference_mode(False)
    @torch.enable_grad()
    def explain_positives(self, image, criterion="YoudenJ"):
        """Explain scores strictly above their thresholds. The API also includes ties."""
        thresholds = load_thresholds(
            ROOT / "reports/operating_points/thresholds_oof.csv", DISEASES, criterion=criterion
        )
        image_batch = image_tensor(image).unsqueeze(0)
        probabilities = self.predict(image_batch)[0]
        return [
            dict(
                self._build_explanation(image, image_batch, probabilities, disease_index),
                threshold=threshold,
                criterion=criterion,
            )
            for disease_index, threshold in enumerate(thresholds.values())
            if float(probabilities[disease_index]) > threshold
        ]

    def _build_explanation(self, image, image_batch, probabilities, disease_index):
        overlay = grad_cam.overlay(image, self._compute_grad_cam(image_batch, disease_index))
        png_buffer = io.BytesIO()
        overlay.save(png_buffer, "PNG")
        return {
            "disease": DISEASES[disease_index],
            "probability": float(probabilities[disease_index]),
            "cam_model": "densenet121",
            "mime_type": "image/png",
            "overlay_base64": base64.b64encode(png_buffer.getvalue()).decode("ascii"),
        }
