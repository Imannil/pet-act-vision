from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class Sample:
    path: Path
    label: int
    class_name: str


def load_manifest(manifest_path: str | Path) -> List[Sample]:
    p = Path(manifest_path)
    if not p.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    samples: List[Sample] = []
    with open(p, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            samples.append(
                Sample(
                    path=Path(row["sample_path"]),
                    label=int(row["label"]),
                    class_name=str(row["class_name"]),
                )
            )
    if len(samples) == 0:
        raise ValueError(f"Empty manifest: {manifest_path}")
    return samples


class PetVideoDataset(Dataset[Tuple[torch.Tensor, torch.Tensor]]):
    """
    Loads preprocessed .npz samples produced by `src.data.preprocess_video`.

    Each item:
      x: float tensor (T, 3, 224, 224)
      y: long tensor ()
    """

    def __init__(self, samples: List[Sample]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        s = self.samples[idx]
        data = np.load(s.path)
        frames = data["frames"].astype(np.float32)  # (T,3,H,W)
        label = int(data["label"])
        x = torch.from_numpy(frames)
        y = torch.tensor(label, dtype=torch.long)
        return x, y

