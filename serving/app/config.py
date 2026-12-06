"""Read API settings from the environment at import time."""

import os

from cxr_cad.constants import DISEASES as DISEASES

from . import AICORE_DIR as AICORE_DIR

MODEL_VERSION = os.getenv("MODEL_VERSION", "v0.0.1-dummy")
MODEL_BACKEND = os.getenv("MODEL_BACKEND", "dummy")  # dummy | ensemble | frozen
ARTIFACT_DIR = os.getenv("ARTIFACT_DIR", "artifacts")
DEVICE = os.getenv("DEVICE", "auto")  # auto | cpu | cuda
THRESHOLD_CRITERION = os.getenv(
    "THRESHOLD_CRITERION", "YoudenJ"
)  # YoudenJ | Sensitivity90 | Specificity90
USE_TTA = os.getenv("USE_TTA", "false").lower() == "true"
DETECT_THRESHOLD = float(os.getenv("DETECT_THRESHOLD", "0.5"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))
ALLOWED_CONTENT_TYPES = {"image/png", "image/jpeg"}
TORCH_THREADS = int(os.getenv("TORCH_THREADS", "0"))  # Zero keeps the PyTorch default.
HEATMAP_MAX_SIDE = int(os.getenv("HEATMAP_MAX_SIDE", "512"))  # Pixels
GRADCAM_IMPL = os.getenv("GRADCAM_IMPL", "fast")  # fast | official
