from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(examples=["healthy"])
    model_loaded: bool
    model_version: str
    timestamp: str


class PredictResponse(BaseModel):
    predictions: dict[str, float] = Field(
        description="Probabilities from 0 to 1 for the 14 findings."
    )
    detected_diseases: list[str] = Field(
        description="Findings at or above their respective thresholds."
    )
    top1_disease: str
    top1_probability: float
    gradcam_heatmap: str = Field(description="Base64 PNG data URI for the highest-scoring finding.")
    gradcam_activation: list[list[float]] | None = Field(
        default=None,
        description="Native Grad-CAM grid in [0, 1] for the top finding when include_cam=true.",
    )
    inference_time_ms: int


class ErrorResponse(BaseModel):
    detail: str
