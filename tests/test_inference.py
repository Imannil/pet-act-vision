"""Unit tests for inference (predict) module."""
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from src.inference.predict import predict_video, get_extracted_frames_rgb
from src.models.video_model import PetActivityModel


@pytest.fixture
def minimal_config() -> dict:
    return {
        "data": {"classes": ["sleeping", "eating", "playing"]},
        "preprocessing": {
            "sequence_length": 8,
            "frame_sampling_rate": 2,
            "resize": [224, 224],
        },
        "training": {"backbone": "resnet18", "rnn_type": "lstm", "rnn_hidden_size": 64, "rnn_layers": 1},
        "artifacts": {},
    }


def test_predict_video_tensor_shape(minimal_config: dict, tmp_path: Path) -> None:
    """Test that predict_video returns expected keys and probability sums to 1."""
    import cv2
    # Create a minimal video file (a few frames)
    w, h, n = 320, 240, 30
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(tmp_path / "test.mp4"), fourcc, 10.0, (w, h))
    for _ in range(n):
        frame = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
        out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    out.release()
    video_path = tmp_path / "test.mp4"

    model = PetActivityModel(
        num_classes=3,
        backbone="resnet18",
        rnn_type="lstm",
        rnn_hidden_size=64,
        rnn_layers=1,
        pretrained_backbone=False,
        freeze_backbone=True,
    )
    idx_to_class = {0: "sleeping", 1: "eating", 2: "playing"}

    result = predict_video(video_path, model, minimal_config, idx_to_class, device="cpu")
    assert "prediction" in result
    assert "confidence" in result
    assert "probabilities" in result
    assert result["prediction"] in idx_to_class.values()
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-5
    assert abs(result["confidence"] - result["probabilities"][result["prediction"]]) < 1e-4


def test_get_extracted_frames_rgb(minimal_config: dict, tmp_path: Path) -> None:
    import cv2
    w, h, n = 320, 240, 40
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(tmp_path / "clip.mp4"), fourcc, 10.0, (w, h))
    for _ in range(n):
        frame = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
        out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    out.release()

    frames = get_extracted_frames_rgb(tmp_path / "clip.mp4", minimal_config, max_frames=8)
    assert len(frames) <= 8
    assert all(f.ndim == 3 and f.shape[-1] == 3 for f in frames)
    assert all(f.shape[0] == 224 and f.shape[1] == 224 for f in frames)
