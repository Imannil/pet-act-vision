"""Inference: video file -> prediction, confidence, per-class probabilities."""

from __future__ import annotations

import json
import argparse
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from src.features.extract_frames import (
    FrameExtractionConfig,
    extract_frame_sequence_rgb,
    normalize_sequence_to_chw_float,
)
from src.models.video_model import PetActivityModel
from src.utils import load_config, load_json, resolve_device

import logging
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def load_model_and_config(
    config_path: str | Path,
    checkpoint_path: str | Path | None = None,
) -> tuple[PetActivityModel, Dict[str, Any], Dict[int, str]]:
    cfg = load_config(config_path)
    ckpt_path = Path(checkpoint_path or cfg["artifacts"]["model_path"])
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_cfg = ckpt.get("config", cfg)
    model = PetActivityModel(
        num_classes=len(model_cfg["data"]["classes"]),
        backbone=model_cfg["training"].get("backbone", "resnet18"),
        rnn_type=model_cfg["training"].get("rnn_type", "lstm"),
        rnn_hidden_size=int(model_cfg["training"].get("rnn_hidden_size", 256)),
        rnn_layers=int(model_cfg["training"].get("rnn_layers", 1)),
        pretrained_backbone=False,
        freeze_backbone=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    device = resolve_device(model_cfg["training"].get("device", "auto"))
    model = model.to(device)
    model.eval()

    label_map_path = Path(model_cfg["artifacts"]["label_map_path"])
    if label_map_path.exists():
        class_to_idx = load_json(label_map_path)
        idx_to_class = {int(v): k for k, v in class_to_idx.items()}
    else:
        classes = model_cfg["data"]["classes"]
        idx_to_class = {i: c for i, c in enumerate(classes)}

    return model, model_cfg, idx_to_class


def predict_video(
    video_path: str | Path,
    model: PetActivityModel,
    config: Dict[str, Any],
    idx_to_class: Dict[int, str],
    device: str = "cpu",
) -> Dict[str, Any]:
    fe_cfg = FrameExtractionConfig(
        sequence_length=int(config["preprocessing"]["sequence_length"]),
        frame_sampling_rate=int(config["preprocessing"]["frame_sampling_rate"]),
        resize_hw=(
            int(config["preprocessing"]["resize"][0]),
            int(config["preprocessing"]["resize"][1]),
        ),
    )
    seq_rgb = extract_frame_sequence_rgb(video_path, fe_cfg)
    seq_chw = normalize_sequence_to_chw_float(seq_rgb)
    x = torch.from_numpy(seq_chw).float().unsqueeze(0).to(device)  # (1, T, 3, H, W)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    pred_idx = int(np.argmax(probs))
    prediction = idx_to_class.get(pred_idx, "unknown")
    confidence = float(probs[pred_idx])
    probabilities = {idx_to_class.get(i, str(i)): float(probs[i]) for i in range(len(probs))}

    return {
        "prediction": prediction,
        "confidence": round(confidence, 4),
        "probabilities": probabilities,
    }


def get_extracted_frames_rgb(
    video_path: str | Path,
    config: Dict[str, Any],
    max_frames: int = 16,
) -> List[np.ndarray]:
    """Return list of RGB frames (H, W, 3) uint8 for preview."""
    fe_cfg = FrameExtractionConfig(
        sequence_length=int(config["preprocessing"]["sequence_length"]),
        frame_sampling_rate=int(config["preprocessing"]["frame_sampling_rate"]),
        resize_hw=(
            int(config["preprocessing"]["resize"][0]),
            int(config["preprocessing"]["resize"][1]),
        ),
    )
    seq_rgb = extract_frame_sequence_rgb(video_path, fe_cfg)  # (T, H, W, 3)
    frames = [seq_rgb[i] for i in range(min(max_frames, len(seq_rgb)))]
    return frames


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", help="Path to video file")
    ap.add_argument("--config", default="configs/training_config.yaml")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--output-json", default=None, help="Write result JSON here")
    args = ap.parse_args()

    device = resolve_device("auto")
    model, config, idx_to_class = load_model_and_config(args.config, args.checkpoint)
    model = model.to(device)

    result = predict_video(args.video, model, config, idx_to_class, device)
    out = json.dumps(result, indent=2)
    print(out)
    if args.output_json:
        Path(args.output_json).write_text(out, encoding="utf-8")
        logger.info("Wrote %s", args.output_json)


if __name__ == "__main__":
    main()
