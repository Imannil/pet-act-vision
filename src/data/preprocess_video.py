from __future__ import annotations

import argparse
import csv
import hashlib
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from src.features.extract_frames import (
    FrameExtractionConfig,
    extract_frame_sequence_rgb,
    normalize_sequence_to_chw_float,
)
from src.utils import build_label_maps, ensure_dir, load_config, save_json


def _sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


def _discover_videos(raw_dir: Path, classes: List[str], max_per_class: int | None) -> List[Tuple[Path, str]]:
    items: List[Tuple[Path, str]] = []
    for cls in classes:
        cls_dir = raw_dir / cls
        if not cls_dir.exists():
            continue
        vids = sorted([p for p in cls_dir.glob("*.mp4") if p.is_file()])
        if max_per_class is not None:
            vids = vids[: int(max_per_class)]
        items.extend([(p, cls) for p in vids])
    return items


def preprocess_dataset(config_path: str | os.PathLike) -> Path:
    cfg = load_config(config_path)
    raw_dir = Path(cfg["data"]["raw_dir"])
    processed_dir = ensure_dir(cfg["data"]["processed_dir"])
    classes = list(cfg["data"]["classes"])
    max_per_class = cfg["preprocessing"].get("max_videos_per_class", None)

    class_to_idx, _ = build_label_maps(classes)

    fe_cfg = FrameExtractionConfig(
        sequence_length=int(cfg["preprocessing"]["sequence_length"]),
        frame_sampling_rate=int(cfg["preprocessing"]["frame_sampling_rate"]),
        resize_hw=(int(cfg["preprocessing"]["resize"][0]), int(cfg["preprocessing"]["resize"][1])),
    )

    videos = _discover_videos(raw_dir, classes, max_per_class)
    if len(videos) == 0:
        raise SystemExit(
            f"No videos found under {raw_dir}. Expected data/raw/<class>/*.mp4 for classes: {classes}"
        )

    manifest_path = processed_dir / "manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["sample_path", "label", "class_name", "source_video"])
        w.writeheader()

        for video_path, cls in tqdm(videos, desc="Preprocessing videos"):
            out_name = f"{cls}__{_sha1(str(video_path))}.npz"
            out_path = processed_dir / out_name

            if out_path.exists():
                w.writerow(
                    {
                        "sample_path": str(out_path.as_posix()),
                        "label": class_to_idx[cls],
                        "class_name": cls,
                        "source_video": str(video_path.as_posix()),
                    }
                )
                continue

            seq_rgb = extract_frame_sequence_rgb(video_path, fe_cfg)  # (T,H,W,3) uint8
            seq_chw = normalize_sequence_to_chw_float(seq_rgb)  # (T,3,H,W) float32

            np.savez_compressed(
                out_path,
                frames=seq_chw.astype(np.float32),
                label=np.int64(class_to_idx[cls]),
                class_name=np.array(cls),
                source_video=np.array(str(video_path.as_posix())),
            )

            w.writerow(
                {
                    "sample_path": str(out_path.as_posix()),
                    "label": class_to_idx[cls],
                    "class_name": cls,
                    "source_video": str(video_path.as_posix()),
                }
            )

    label_map_path = Path(cfg["artifacts"]["label_map_path"])
    ensure_dir(label_map_path.parent)
    save_json(label_map_path, class_to_idx)
    return manifest_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to configs/training_config.yaml")
    args = ap.parse_args()

    manifest = preprocess_dataset(args.config)
    print(f"Wrote manifest: {manifest}")


if __name__ == "__main__":
    main()

