"""Review a chest X-ray and its model scores from the CXR-CAD API."""

import base64
import io
import json
import os
from html import escape
from pathlib import Path
from string import Template

import contourpy
import numpy as np
import requests
import streamlit as st
from PIL import Image, ImageFilter

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
ASSETS = Path(__file__).parent


def api_status() -> tuple[str, str]:
    try:
        response = requests.get(f"{API_URL}/health", timeout=3)
        response.raise_for_status()
        health = response.json()
    except (requests.RequestException, ValueError):
        return "offline", "API offline"
    if not health.get("model_loaded"):
        return "offline", "Model unavailable"
    return "online", f"API online · Model {health['model_version']}"


def request_prediction(uploaded):
    try:
        response = requests.post(
            f"{API_URL}/predict",
            params={"include_cam": "true"},
            files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
            timeout=30,
        )
    except requests.RequestException:
        st.error("Cannot reach the API. Check the connection and try again.")
        return None
    try:
        body = response.json()
    except ValueError:
        st.error(f"The API response was not valid JSON (HTTP {response.status_code}).")
        return None
    if response.status_code != 200:
        st.error(
            f"Prediction failed (HTTP {response.status_code}): {body.get('detail', 'Unknown error')}"
        )
        return None
    return body


def preview_uri(uploaded) -> tuple[str, tuple[int, int]]:
    """Limit browser memory use and strip metadata from the displayed image."""
    with Image.open(io.BytesIO(uploaded.getvalue())) as image:
        image.thumbnail((2048, 2048))
        preview = image.convert("RGB")
        preview.info.clear()
        output = io.BytesIO()
        preview.save(output, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")
    return uri, preview.size


def contour_uri(activation, size: tuple[int, int]) -> str:
    """Trace relative Grad-CAM levels on the same pixel grid as the heatmap."""
    if activation is None:
        return ""
    values = np.asarray(activation, dtype=np.float32)
    if values.ndim != 2 or not values.size or np.ptp(values) < 1e-6:
        return ""
    width, height = size
    scale = 800 / max(size)
    width, height = width * scale, height * scale
    field = Image.fromarray(values).resize((256, 256), Image.Resampling.BILINEAR)
    # Lightly smooth the display grid to soften corners between coarse CAM cells.
    field = field.point(lambda x: x * 255).convert("L").filter(ImageFilter.GaussianBlur(5))
    field = np.asarray(field, dtype=np.float32) / 255
    # Extend the field beyond the frame so clipped regions have no artificial border.
    axis = (np.arange(-2, 258) + 0.5) / 256
    grid = contourpy.contour_generator(
        x=axis * width, y=axis * height, z=np.pad(field, 2, mode="edge"), fill_type="OuterOffset"
    )
    paths = []
    for level, color, opacity in [(0.40, "#ffaf26", 0.07), (0.70, "#ff3e48", 0.16)]:
        polygons, offsets = grid.filled(level, 1.01)
        for polygon, rings in zip(polygons, offsets, strict=True):
            path = "".join(
                "M" + " ".join(f"{x:.2f},{y:.2f}" for x, y in polygon[start:end]) + "Z"
                for start, end in zip(rings[:-1], rings[1:], strict=True)
            )
            paths.append(
                f'<path d="{path}" fill="{color}" fill-opacity="{opacity}" stroke="{color}"/>'
            )
    if not paths:
        return ""
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        'fill-rule="evenodd" stroke-width="2.2" stroke-dasharray="5 5" stroke-linecap="round">'
        + "".join(paths)
        + "</svg>"
    )
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode("ascii")


def score_row(name: str, score: float, detected: bool) -> str:
    badge = '<span class="tag">Detected</span>' if detected else ""
    return f"""
    <div class="score-row">
      <span>{escape(name)}</span>{badge}
      <meter min="0" max="1" value="{score}" aria-label="{escape(name)}"></meter>
      <strong title="{score:.4f}">{score:.1%}</strong>
    </div>"""


def show_result(uploaded, result):
    scores = sorted(result["predictions"].items(), key=lambda item: item[1], reverse=True)
    detected = result["detected_diseases"]
    rows = "".join(score_row(name, float(score), name in detected) for name, score in scores)
    findings = ", ".join(escape(name) for name, _ in scores if name in detected)
    report = {
        key: result[key]
        for key in (
            "predictions",
            "detected_diseases",
            "top1_disease",
            "top1_probability",
            "inference_time_ms",
        )
    }
    original, size = preview_uri(uploaded)
    contours = contour_uri(result.get("gradcam_activation"), size)
    template = Template((ASSETS / "viewer.html").read_text(encoding="utf-8"))
    st.html(
        template.substitute(
            original=original,
            original_active="false" if contours else "true",
            contour_layer=(
                f'<img class="contours" src="{contours}" alt="Grad-CAM contours">'
                if contours
                else ""
            ),
            overlay_active="true" if contours else "false",
            overlay_disabled="" if contours else " disabled",
            overlay_description=(
                f"{escape(result['top1_disease'])} · Highest score"
                if contours
                else "Overlay unavailable"
            ),
            caption=(
                'Relative activation <span class="amber">40%</span><span class="red">70%</span> '
                "<span>Not lesion boundaries</span>"
                if contours
                else "Original X-ray"
            ),
            highest=escape(result["top1_disease"]),
            probability=f"{result['top1_probability']:.1%}",
            findings=findings or "No findings met their detection thresholds.",
            count=len(detected),
            total=len(scores),
            rows=rows,
            elapsed=int(result["inference_time_ms"]),
            report=base64.b64encode(json.dumps(report, indent=2).encode()).decode("ascii"),
        )
    )
    # Only the bundled viewer controls run as JavaScript. API data stays in sanitized HTML.
    script = (ASSETS / "viewer.js").read_text(encoding="utf-8")
    st.html(f"<script>{script}</script>", unsafe_allow_javascript=True)


def reset_upload():
    st.session_state.scan_id += 1


def main():
    st.set_page_config(page_title="CXR-CAD | Chest X-ray Review", layout="wide")
    st.html(ASSETS / "dashboard.css")
    status, message = api_status()
    st.html(f"""
        <header class="toolbar">
          <strong class="brand"><i></i>CXR-CAD</strong>
          <span class="active-page">X-rays</span>
          <details class="help"><summary>How it works</summary>
            <div>Upload a frontal PA or AP chest X-ray. The model scores 14 findings independently.
            Grad-CAM highlights areas that influenced the highest-scoring prediction.
            It does not outline lesions.</div>
          </details>
          <span class="status {status}">{escape(message)}</span>
        </header>
        <h1 class="page-title">Chest X-ray review</h1>
    """)
    st.session_state.setdefault("scan_id", 0)
    reset = st.empty()
    uploaded = st.file_uploader(
        "Upload a chest X-ray",
        type=["png", "jpg", "jpeg"],
        label_visibility="collapsed",
        key=f"scan_{st.session_state.scan_id}",
    )
    if uploaded is not None:
        reset.button("New X-ray", icon=":material/arrow_back:", on_click=reset_upload)
        with st.spinner("Analyzing the X-ray…"):
            result = request_prediction(uploaded)
        if result is not None:
            show_result(uploaded, result)
    st.html(
        '<div class="notice">For educational use only. Do not use for clinical diagnosis.</div>'
    )


if __name__ == "__main__":
    main()
