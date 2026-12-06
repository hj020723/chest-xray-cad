import io
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import config
from app.main import app


@pytest.fixture(scope="module")
def client():
    # Enter the lifespan context so startup loads the model.
    with TestClient(app) as test_client:
        yield test_client


def make_image_bytes(image_format="PNG"):
    image_buffer = io.BytesIO()
    Image.new("L", (256, 256), 128).save(image_buffer, format=image_format)
    return image_buffer.getvalue()


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy" and body["model_loaded"] is True


def test_predict_schema(client):
    response = client.post("/predict", files={"file": ("x.png", make_image_bytes(), "image/png")})
    assert response.status_code == 200
    body = response.json()
    assert set(body["predictions"]) == set(config.DISEASES)
    assert all(0 <= probability <= 1 for probability in body["predictions"].values())
    assert body["top1_disease"] in config.DISEASES
    assert body["gradcam_heatmap"].startswith("data:image/png;base64,")
    assert isinstance(body["inference_time_ms"], int)
    assert "gradcam_activation" not in body


def test_optional_activation_grid(client):
    files = {"file": ("x.png", make_image_bytes(), "image/png")}
    default = client.post("/predict", files=files).json()
    result = client.post("/predict?include_cam=true", files=files).json()
    grid = result["gradcam_activation"]
    assert grid and grid[0]
    assert all(len(row) == len(grid[0]) for row in grid)
    assert all(0 <= value <= 1 for row in grid for value in row)
    for field in ("predictions", "detected_diseases", "top1_disease", "gradcam_heatmap"):
        assert result[field] == default[field]


def test_predict_jpeg(client):
    response = client.post(
        "/predict", files={"file": ("x.jpg", make_image_bytes("JPEG"), "image/jpeg")}
    )
    assert response.status_code == 200


def test_invalid_content_type(client):
    response = client.post("/predict", files={"file": ("x.txt", b"hello", "text/plain")})
    assert response.status_code == 415
    assert "Unsupported content type: text/plain" in response.json()["detail"]


def test_corrupt_image(client):
    response = client.post("/predict", files={"file": ("x.png", b"not an image", "image/png")})
    assert response.status_code == 400
    assert "Upload a valid PNG or JPEG file" in response.json()["detail"]


def test_invalid_png_checksum(client):
    data = bytearray(make_image_bytes())
    data[data.index(b"IDAT") + 4] ^= 1
    response = client.post("/predict", files={"file": ("x.png", bytes(data), "image/png")})
    assert response.status_code == 400
    assert "Upload a valid PNG or JPEG file" in response.json()["detail"]


def test_image_exceeding_pixel_limit(client, monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    response = client.post("/predict", files={"file": ("x.png", make_image_bytes(), "image/png")})
    assert response.status_code == 400
    assert "Image dimensions exceed" in response.json()["detail"]


def test_mislabeled_image_format(client):
    response = client.post(
        "/predict", files={"file": ("x.png", make_image_bytes("GIF"), "image/png")}
    )
    assert response.status_code == 400
    assert "Unsupported image format: GIF" in response.json()["detail"]


def test_model_unavailable(client, monkeypatch):
    monkeypatch.setattr(app, "state", SimpleNamespace(model=None))
    response = client.post("/predict", files={"file": ("x.png", make_image_bytes(), "image/png")})
    assert response.status_code == 503
    assert response.json()["detail"] == "The model is not loaded."


def test_oversize_request_is_rejected_before_decoding(client, monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", 1)
    response = client.post(
        "/predict", files={"file": ("large.png", bytes(1024**2 + 1), "image/png")}
    )
    assert response.status_code == 413
    assert "1 MiB upload limit" in response.json()["detail"]


def test_threshold_includes_equality(client, monkeypatch):
    model = app.state.model
    monkeypatch.setattr(model, "thresholds", {"Mass": 0.25, "Edema": 0.5})
    monkeypatch.setattr(
        model,
        "predict_and_explain",
        lambda image: ({"Mass": 0.25, "Edema": 0.49}, "data:image/png;base64,"),
    )
    result = client.post(
        "/predict", files={"file": ("x.png", make_image_bytes(), "image/png")}
    ).json()
    assert result["detected_diseases"] == ["Mass"]
    assert result["top1_disease"] == "Edema"
