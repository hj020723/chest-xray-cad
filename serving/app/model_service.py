"""Serve simulated predictions, exported models, or the frozen NIH ensemble."""

import base64
import hashlib
import io
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from cxr_cad.constants import IMAGENET_MEAN, IMAGENET_STD, SUPPORTED_MODELS

from . import config
from .calibration import load_platt, load_thresholds, platt_probs, soft_vote
from .image_utils import overlay_heatmap, to_base64_png


def _format_probabilities(scores, digits=6) -> dict[str, float]:
    return {
        disease: round(float(probability), digits)
        for disease, probability in zip(config.DISEASES, scores, strict=True)
    }


def _resolve_device(requested_device):
    import torch

    if config.TORCH_THREADS > 0:
        torch.set_num_threads(config.TORCH_THREADS)
    device_name = requested_device or config.DEVICE
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device_name)


class ModelService(Protocol):
    """Return per-disease probabilities and a PNG data URI for the top prediction."""

    version: str
    thresholds: dict[str, float]

    def predict(self, image: Image.Image) -> dict[str, float]: ...
    def gradcam(self, image: Image.Image, disease: str) -> Image.Image: ...
    def predict_with_cam(self, image: Image.Image) -> tuple[dict[str, float], str, np.ndarray]: ...

    def predict_and_explain(self, image: Image.Image) -> tuple[dict[str, float], str]:
        probabilities, overlay, _ = self.predict_with_cam(image)
        return probabilities, overlay


class DummyModel(ModelService):
    """Simulate repeatable predictions from an image hash for API and dashboard tests."""

    version = config.MODEL_VERSION
    thresholds = {disease: config.DETECT_THRESHOLD for disease in config.DISEASES}

    def predict(self, image: Image.Image) -> dict[str, float]:
        seed = int(hashlib.md5(image.tobytes()[:4096]).hexdigest(), 16) % (2**32)
        rng = np.random.default_rng(seed)
        probabilities = rng.beta(0.6, 2.0, size=len(config.DISEASES))
        return _format_probabilities(probabilities, digits=4)

    @staticmethod
    def _activation() -> np.ndarray:
        row_grid, column_grid = np.mgrid[0:224, 0:224]
        return np.exp(-(((row_grid - 123) ** 2 + (column_grid - 134) ** 2) / (2 * 40**2)))

    def gradcam(self, image: Image.Image, disease: str) -> Image.Image:
        return overlay_heatmap(image, self._activation())

    def predict_with_cam(self, image: Image.Image):
        cam = self._activation()
        return self.predict(image), to_base64_png(overlay_heatmap(image, cam)), cam


class EnsembleModel(ModelService):
    """Run exported models with Lanczos resizing and optional horizontal flips."""

    def __init__(self, artifact_dir=None, device=None, criterion=None, use_tta=None):
        import torch

        from cxr_cad.models.backbones import build_model

        self.torch = torch
        self.mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
        self.std = np.asarray(IMAGENET_STD, dtype=np.float32)[:, None, None]
        artifact_dir = Path(artifact_dir or config.ARTIFACT_DIR)
        self.use_tta = config.USE_TTA if use_tta is None else use_tta
        self.version = config.MODEL_VERSION
        self.device = _resolve_device(device)

        self.nets, self.platt = {}, {}
        for model_name in SUPPORTED_MODELS:
            path = artifact_dir / model_name / "final_model.pth"
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if checkpoint.get("model_name") != model_name:
                raise ValueError(f"Expected model {model_name} in checkpoint {path}")
            if checkpoint.get("diseases") != config.DISEASES:
                raise ValueError(f"Disease order mismatch in checkpoint {path}")
            network = build_model(model_name, pretrained=False)
            network.load_state_dict(checkpoint["model_state_dict"], strict=True)
            self.nets[model_name] = network.to(self.device).eval()
            self.platt[model_name] = load_platt(
                artifact_dir / "calibration" / model_name / "calibration_parameters.json",
                config.DISEASES,
            )

        self.thresholds = load_thresholds(
            artifact_dir / "thresholds_oof.csv",
            config.DISEASES,
            model="soft_voting_ensemble",
            criterion=criterion or config.THRESHOLD_CRITERION,
        )
        # Warm up both networks and the heatmap path before the first request.
        self._run_inference(Image.new("L", (224, 224), 128), cam_for="top1")

    def _prepare_input(self, image: Image.Image):
        grayscale = image.convert("L")
        if grayscale.size != (224, 224):
            grayscale = grayscale.resize((224, 224), Image.LANCZOS)
        pixels = np.asarray(grayscale, dtype=np.float32) / 255.0
        model_input = np.stack([pixels, pixels, pixels], axis=0)
        model_input = (model_input - self.mean) / self.std
        return self.torch.from_numpy(model_input).unsqueeze(0).to(self.device)

    def _run_inference(self, image: Image.Image, cam_for=None):
        """Return ensemble probabilities and an optional DenseNet activation map.

        Set cam_for to "top1" or a disease name. The map uses the original view's
        features and classifier weights, even when scores include flipped views.
        """
        torch = self.torch
        model_input = self._prepare_input(image)
        densenet, efficientnet = self.nets["densenet121"], self.nets["efficientnet_b0"]
        with torch.inference_mode():
            activations = torch.relu(densenet.features(model_input))
            logits = {
                "densenet121": densenet.classifier(activations.mean(dim=(2, 3)))[0],
                "efficientnet_b0": efficientnet(model_input)[0],
            }
            flipped_input = torch.flip(model_input, dims=[3]) if self.use_tta else None
            model_probabilities = []
            for model_name, model_logits in logits.items():
                platt_parameters = self.platt[model_name]
                calibrated_probabilities = platt_probs(
                    model_logits.float().cpu().numpy(), *platt_parameters
                )
                if flipped_input is not None:
                    flipped_logits = self.nets[model_name](flipped_input)[0].float().cpu().numpy()
                    calibrated_probabilities = 0.5 * (
                        calibrated_probabilities + platt_probs(flipped_logits, *platt_parameters)
                    )
                model_probabilities.append(calibrated_probabilities)
            probabilities = soft_vote(model_probabilities)

            cam = None
            if cam_for is not None:
                disease_index = (
                    int(np.argmax(probabilities))
                    if cam_for == "top1"
                    else config.DISEASES.index(cam_for)
                )
                classifier_weights = densenet.classifier.weight[disease_index]
                cam_tensor = torch.relu(
                    (classifier_weights[:, None, None] * activations[0]).sum(dim=0)
                )
                cam = cam_tensor.float().cpu().numpy()
                cam = cam / cam.max() if cam.max() > 0 else cam
        return probabilities, cam

    def predict(self, image: Image.Image) -> dict[str, float]:
        probabilities, _ = self._run_inference(image)
        return _format_probabilities(probabilities)

    def gradcam(self, image: Image.Image, disease: str) -> Image.Image:
        _, cam = self._run_inference(image, cam_for=disease)
        return overlay_heatmap(image, cam)

    def predict_with_cam(self, image: Image.Image):
        probabilities, cam = self._run_inference(image, cam_for="top1")
        result = _format_probabilities(probabilities)
        return result, to_base64_png(overlay_heatmap(image, cam)), cam


class FrozenModel(ModelService):
    """Serve the frozen NIH ensemble with DenseNet Grad-CAM overlays."""

    def __init__(self, aicore_dir=None, device=None, criterion=None):
        from cxr_cad.inference import ensemble

        root = Path(aicore_dir or config.AICORE_DIR).resolve()
        if ensemble.ROOT != root:
            raise RuntimeError(f"Expected model source in {root}, found {ensemble.ROOT}")
        self.ens = ensemble.FrozenEnsemble(device=_resolve_device(device))
        self.version = config.MODEL_VERSION
        self.thresholds = load_thresholds(
            root / "reports/operating_points/thresholds_oof.csv",
            config.DISEASES,
            criterion=criterion or config.THRESHOLD_CRITERION,
        )
        # Warm up inference and PNG encoding before accepting requests.
        self.predict_and_explain(Image.new("RGB", (224, 224), (128, 128, 128)))

    def predict(self, image: Image.Image) -> dict[str, float]:
        from cxr_cad.inference.ensemble import image_tensor

        return _format_probabilities(self.ens.predict(image_tensor(image).unsqueeze(0))[0])

    def gradcam(self, image: Image.Image, disease: str) -> Image.Image:
        explanation = self.ens.explain(self._prepare_overlay_image(image), disease)
        return Image.open(io.BytesIO(base64.b64decode(explanation["overlay_base64"])))

    @staticmethod
    def _prepare_overlay_image(image: Image.Image) -> Image.Image:
        thumbnail = image.copy()
        thumbnail.thumbnail(
            (config.HEATMAP_MAX_SIDE, config.HEATMAP_MAX_SIDE), Image.Resampling.BILINEAR
        )
        return thumbnail

    def predict_with_cam(self, image: Image.Image):
        fast = config.GRADCAM_IMPL != "official"
        scores, overlay, cam = self.ens.predict_with_cam(
            image, self._prepare_overlay_image(image), fast=fast
        )
        png = to_base64_png(overlay, compress_level=1 if fast else -1)
        return _format_probabilities(scores), png, cam


def load_model() -> ModelService:
    if config.MODEL_BACKEND == "dummy":
        return DummyModel()
    if config.MODEL_BACKEND == "ensemble":
        return EnsembleModel()
    if config.MODEL_BACKEND == "frozen":
        return FrozenModel()
    raise ValueError(f"Unknown MODEL_BACKEND={config.MODEL_BACKEND}")
