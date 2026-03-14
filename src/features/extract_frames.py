from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class FrameExtractionConfig:
    sequence_length: int = 16
    frame_sampling_rate: int = 2
    resize_hw: Tuple[int, int] = (224, 224)


def _read_all_frames_bgr(video_path: str | Path) -> List[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Failed to open video: {video_path}")

    frames: List[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)

    cap.release()
    if len(frames) == 0:
        raise ValueError(f"No frames decoded from: {video_path}")
    return frames


def extract_frame_sequence_rgb(
    video_path: str | Path,
    cfg: FrameExtractionConfig,
) -> np.ndarray:
    """
    Returns a fixed-length frame sequence as uint8 RGB with shape:
      (T, H, W, 3)
    """
    frames_bgr = _read_all_frames_bgr(video_path)
    sampled = frames_bgr[:: max(1, int(cfg.frame_sampling_rate))]
    if len(sampled) == 0:
        sampled = frames_bgr

    if len(sampled) >= cfg.sequence_length:
        idxs = np.linspace(0, len(sampled) - 1, cfg.sequence_length).astype(int)
        picked = [sampled[i] for i in idxs.tolist()]
    else:
        picked = sampled[:]
        while len(picked) < cfg.sequence_length:
            picked.append(sampled[-1])

    out: List[np.ndarray] = []
    h, w = cfg.resize_hw
    for f in picked:
        resized = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        out.append(rgb)

    return np.stack(out, axis=0).astype(np.uint8)


def normalize_sequence_to_chw_float(seq_rgb_uint8: np.ndarray) -> np.ndarray:
    """
    Converts (T, H, W, 3) uint8 RGB to (T, 3, H, W) float32 normalized like torchvision.
    """
    if seq_rgb_uint8.ndim != 4 or seq_rgb_uint8.shape[-1] != 3:
        raise ValueError(f"Expected (T,H,W,3), got {seq_rgb_uint8.shape}")

    x = (seq_rgb_uint8.astype(np.float32) / 255.0).transpose(0, 3, 1, 2)  # T,C,H,W
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[None, :, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[None, :, None, None]
    return (x - mean) / std

