"""FastAPI app: GET /health, POST /predict (video upload)."""

from __future__ import annotations

import base64
import io
import logging
import io
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.inference.predict import (
    load_model_and_config,
    predict_video,
    get_extracted_frames_rgb,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="PetActVision API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy-loaded model state
_model_state: Dict[str, Any] = {"model": None, "config": None, "idx_to_class": None, "device": "cpu"}


def _get_model():
    if _model_state["model"] is not None:
        return
    config_path = Path("configs/training_config.yaml")
    checkpoint_path = Path("models/pet_activity_model.pt")
    if not config_path.exists():
        logger.warning("Config not found; /predict will fail until model is available.")
        return
    if not checkpoint_path.exists():
        logger.warning("Checkpoint not found; /predict will fail until model is trained.")
        return
    try:
        import torch
        from src.utils import resolve_device
        model, config, idx_to_class = load_model_and_config(config_path, checkpoint_path)
        device = resolve_device(config["training"].get("device", "auto"))
        model = model.to(device)
        _model_state["model"] = model
        _model_state["config"] = config
        _model_state["idx_to_class"] = idx_to_class
        _model_state["device"] = device
        logger.info("Model loaded.")
    except Exception as e:
        logger.exception("Failed to load model: %s", e)


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class PredictionResponse(BaseModel):
    prediction: str
    confidence: float
    probabilities: Dict[str, float]
    frames_base64: list[str]
    explanation: str


def _explanation(prediction: str) -> str:
    explanations = {
        "sleeping": "The model detected minimal motion and a resting posture typical of sleeping behavior.",
        "eating": "The model detected head-down posture and repetitive mouth movements consistent with eating.",
        "walking": "The model detected moderate, steady movement and gait patterns typical of walking.",
        "running": "The model detected rapid body movement and high motion intensity typical of running.",
        "playing": "The model detected rapid body movement and object interaction patterns typical of playing behavior.",
        "scratching": "The model detected repetitive paw or body movements against a surface typical of scratching.",
        "grooming": "The model detected licking or self-directed grooming movements typical of grooming behavior.",
    }
    return explanations.get(prediction, f"The model classified this clip as '{prediction}' based on visual and motion features.")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    _get_model()
    return HealthResponse(status="ok", model_loaded=_model_state["model"] is not None)


@app.post("/predict", response_model=PredictionResponse)
async def predict(video: UploadFile = File(...)) -> PredictionResponse:
    _get_model()
    if _model_state["model"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train and save model to models/pet_activity_model.pt")
    if not video.filename or not video.filename.lower().endswith((".mp4", ".avi", ".mov", ".webm")):
        raise HTTPException(status_code=400, detail="Upload a video file (e.g. .mp4)")

    contents = await video.read()
    tmp = Path(f"/tmp/petactvision_{video.filename}")
    try:
        tmp.write_bytes(contents)
        model = _model_state["model"]
        config = _model_state["config"]
        idx_to_class = _model_state["idx_to_class"]
        device = _model_state["device"]
        result = predict_video(tmp, model, config, idx_to_class, device)
        frames = get_extracted_frames_rgb(tmp, config, max_frames=16)
        frames_base64 = []
        for f in frames:
            buf = io.BytesIO()
            Image.fromarray(f).save(buf, format="JPEG", quality=85)
            frames_base64.append(base64.b64encode(buf.getvalue()).decode("ascii"))
        explanation = _explanation(result["prediction"])
        return PredictionResponse(
            prediction=result["prediction"],
            confidence=result["confidence"],
            probabilities=result["probabilities"],
            frames_base64=frames_base64,
            explanation=explanation,
        )
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
