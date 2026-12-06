import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, UploadFile

from . import config
from .image_utils import InvalidImageError, decode_image
from .model_service import load_model
from .schemas import ErrorResponse, HealthResponse, PredictResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("cxr")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model()
    try:
        yield
    finally:
        app.state.model = None


app = FastAPI(
    title="CXR-CAD API",
    description="Score 14 findings on chest radiographs. For education only. Not for clinical diagnosis.",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health():
    model = getattr(app.state, "model", None)
    return HealthResponse(
        status="healthy" if model else "unhealthy",
        model_loaded=model is not None,
        model_version=model.version if model else "none",
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    response_model_exclude_none=True,
    responses={
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        415: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
async def predict(file: UploadFile, include_cam: bool = False):
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(503, "The model is not loaded.")
    if file.content_type not in config.ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            415, f"Unsupported content type: {file.content_type}. Use image/png or image/jpeg."
        )

    max_upload_bytes = config.MAX_UPLOAD_MB * 1024 * 1024
    # Read one extra byte to detect oversize uploads without buffering the entire file.
    image_bytes = await file.read(max_upload_bytes + 1)
    if len(image_bytes) > max_upload_bytes:
        raise HTTPException(413, f"The file exceeds the {config.MAX_UPLOAD_MB} MiB upload limit.")

    started_at = time.perf_counter()
    try:
        image = decode_image(image_bytes)
    except InvalidImageError as error:
        raise HTTPException(400, str(error)) from error

    decoded_at = time.perf_counter()
    activation = None
    if include_cam:
        probabilities, heatmap, cam = model.predict_with_cam(image)
        activation = cam.tolist()
    else:
        probabilities, heatmap = model.predict_and_explain(image)
    inferred_at = time.perf_counter()
    # The highest score can fall below its disease-specific threshold.
    top_disease = max(probabilities, key=probabilities.get)
    detected_diseases = [
        disease
        for disease, probability in probabilities.items()
        if probability >= model.thresholds[disease]
    ]
    finished_at = time.perf_counter()
    logger.info(
        "timing ms: decode=%d infer(+cam+png)=%d post=%d total=%d",
        (decoded_at - started_at) * 1000,
        (inferred_at - decoded_at) * 1000,
        (finished_at - inferred_at) * 1000,
        (finished_at - started_at) * 1000,
    )

    return PredictResponse(
        predictions=probabilities,
        detected_diseases=detected_diseases,
        top1_disease=top_disease,
        top1_probability=probabilities[top_disease],
        gradcam_heatmap=heatmap,
        gradcam_activation=activation,
        inference_time_ms=int((finished_at - started_at) * 1000),
    )
