"""Exercise the dashboard without starting a server or loading model weights."""

import base64
import io
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image

DASHBOARD = Path(__file__).resolve().parents[2] / "serving/dashboard/app.py"


@pytest.fixture
def dashboard(monkeypatch):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    if not all(hasattr(app_test, name) for name in ("file_uploader", "html")):
        pytest.skip("This Streamlit version lacks upload or HTML support in AppTest.")
    import requests

    health = Mock()
    health.json.return_value = {"model_loaded": True, "model_version": "test"}
    monkeypatch.setattr(requests, "get", Mock(return_value=health))
    predict = Mock()
    monkeypatch.setattr(requests, "post", predict)
    app = app_test.from_file(str(DASHBOARD)).run()
    assert not app.exception
    predict.assert_not_called()
    return app, predict


@pytest.fixture
def upload():
    buffer = io.BytesIO()
    Image.new("L", (32, 32), 128).save(buffer, format="PNG")
    return ("test.png", buffer.getvalue(), "image/png")


def test_invalid_response_shows_error(dashboard, upload):
    app, predict = dashboard
    predict.return_value.status_code = 502
    predict.return_value.json.side_effect = ValueError("Invalid JSON")
    app.file_uploader[0].set_value(upload).run()
    assert not app.exception
    assert app.error


@pytest.mark.parametrize("detected", [["Mass"], []])
@pytest.mark.parametrize(
    ("activation", "has_contours"),
    [(None, False), ([[0, 0], [0, 0]], False), ([[0, 1], [0.5, 0]], True)],
)
def test_upload_and_results(dashboard, upload, detected, activation, has_contours):
    app, predict = dashboard
    heatmap = base64.b64encode(upload[1]).decode("ascii")
    predict.return_value.status_code = 200
    predict.return_value.json.return_value = {
        "predictions": {"Edema": 0.49, "Mass": 0.25, "<em>test</em>": 0.01},
        "detected_diseases": detected,
        "top1_disease": "Edema",
        "top1_probability": 0.49,
        "gradcam_heatmap": f"data:image/png;base64,{heatmap}",
        "inference_time_ms": 25,
    }
    if activation is not None:
        predict.return_value.json.return_value["gradcam_activation"] = activation
    app.file_uploader[0].set_value(upload).run()
    assert not app.exception
    assert not app.error
    predict.assert_called_once()
    assert predict.call_args.kwargs["files"]["file"] == upload
    html = "\n".join(node.value for node in app.html)
    assert predict.call_args.kwargs["params"] == {"include_cam": "true"}
    assert html.count("data-view=") == 2
    assert ">Original</button>" in html and ">AI Overlay</button>" in html
    assert "Heatmap" not in html and "data:image/png;base64," + heatmap not in html
    assert ('class="contours"' in html) == has_contours
    assert ("Overlay unavailable" in html) == (not has_contours)
    if has_contours:
        assert 'data-view="overlay" aria-pressed="true">' in html
    else:
        assert 'data-view="overlay" aria-pressed="false" disabled>' in html
        assert 'data-view="original" aria-pressed="true">' in html
    assert "Edema" in html and "49.0%" in html
    assert "All findings" in html and "Mass" in html and "25.0%" in html
    assert "<em>test</em>" not in html
    assert "&lt;em&gt;test&lt;/em&gt;" in html
    assert f"Detected findings ({len(detected)})" in html
    assert ("No findings met their detection thresholds." in html) == (not detected)
    assert html.count(">Detected</span>") == len(detected)

    app.button[0].click().run()
    assert not app.exception
    assert app.file_uploader[0].value is None
    assert all("AI Overlay" not in node.value for node in app.html)
    predict.assert_called_once()
