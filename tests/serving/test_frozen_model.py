"""Check the frozen backend against the bundled model weights."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from PIL import Image  # noqa: E402

from app import config  # noqa: E402

CHECKPOINT_PATH = (
    Path(config.AICORE_DIR) / "checkpoints/final/densenet121/gamma_0/final_off/final_model.pth"
)
pytestmark = pytest.mark.skipif(
    not CHECKPOINT_PATH.exists(), reason="Bundled DenseNet checkpoint not found"
)


def test_frozen_predict_and_explain():
    from app.model_service import FrozenModel

    model = FrozenModel()
    pixels = (np.random.default_rng(0).random((512, 512)) * 255).astype("uint8")
    probabilities, heatmap = model.predict_and_explain(Image.fromarray(pixels).convert("RGB"))
    assert set(probabilities) == set(config.DISEASES)
    assert all(0.0 <= probability <= 1.0 for probability in probabilities.values())
    assert heatmap.startswith("data:image/png;base64,")
    assert set(model.thresholds) == set(config.DISEASES)


def test_fast_matches_official(monkeypatch):
    import base64
    import io

    from app.model_service import FrozenModel

    model = FrozenModel()
    pixels = (np.random.default_rng(1).random((512, 512)) * 255).astype("uint8")
    image = Image.fromarray(pixels).convert("RGB")
    monkeypatch.setattr(config, "GRADCAM_IMPL", "fast")
    fast_probabilities, fast_heatmap = model.predict_and_explain(image)
    monkeypatch.setattr(config, "GRADCAM_IMPL", "official")
    official_probabilities, official_heatmap = model.predict_and_explain(image)
    assert (
        max(
            abs(fast_probabilities[disease] - official_probabilities[disease])
            for disease in config.DISEASES
        )
        < 1e-4
    )

    # Compare decoded pixels because the two paths use different PNG compression levels.
    def decode_heatmap(uri):
        return np.asarray(
            Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))).convert("RGB"), dtype=int
        )

    assert np.abs(decode_heatmap(fast_heatmap) - decode_heatmap(official_heatmap)).max() <= 3
