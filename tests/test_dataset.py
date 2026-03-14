"""Unit tests for data loading and dataset."""
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.dataset import load_manifest, PetVideoDataset, Sample


def test_load_manifest_empty_fails(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("sample_path,label,class_name,source_video\n")
    with pytest.raises(ValueError, match="Empty manifest"):
        load_manifest(manifest)


def test_load_manifest_missing_fails() -> None:
    with pytest.raises(FileNotFoundError, match="Manifest not found"):
        load_manifest(Path("/nonexistent/manifest.csv"))


def test_load_manifest_one_row(tmp_path: Path) -> None:
    npz = tmp_path / "sample.npz"
    frames = np.random.randn(16, 3, 224, 224).astype(np.float32)
    np.savez_compressed(npz, frames=frames, label=np.int64(0))
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "sample_path,label,class_name,source_video\n"
        f'"{npz.as_posix()}",0,sleeping,/raw/sleeping/v1.mp4\n'
    )
    samples = load_manifest(manifest)
    assert len(samples) == 1
    assert samples[0].class_name == "sleeping"
    assert samples[0].label == 0
    assert samples[0].path == npz

    ds = PetVideoDataset(samples)
    assert len(ds) == 1
    x, y = ds[0]
    assert x.shape == (16, 3, 224, 224)
    assert y.item() == 0
    assert x.dtype == torch.float32
    assert y.dtype == torch.long


def test_dataset_batch_shapes(tmp_path: Path) -> None:
    for i in range(3):
        npz = tmp_path / f"s{i}.npz"
        np.savez_compressed(
            npz,
            frames=np.random.randn(16, 3, 224, 224).astype(np.float32),
            label=np.int64(i % 2),
        )
    manifest = tmp_path / "manifest.csv"
    rows = "sample_path,label,class_name,source_video\n"
    for i in range(3):
        rows += f'"{tmp_path.as_posix()}/s{i}.npz",{i % 2},class{i % 2},/raw/v{i}.mp4\n'
    manifest.write_text(rows)
    samples = load_manifest(manifest)
    ds = PetVideoDataset(samples)
    loader = torch.utils.data.DataLoader(ds, batch_size=2, shuffle=False)
    batch_x, batch_y = next(iter(loader))
    assert batch_x.shape == (2, 16, 3, 224, 224)
    assert batch_y.shape == (2,)
