"""Training script with train/val split, early stopping, checkpointing."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from src.data.dataset import load_manifest, PetVideoDataset
from src.models.video_model import build_model_from_config
from src.utils import load_config, resolve_device, ensure_dir

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to configs/training_config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(cfg["training"].get("device", "auto"))
    seed = int(cfg["training"].get("seed", 42))
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)

    processed_dir = Path(cfg["data"]["processed_dir"])
    manifest_path = processed_dir / "manifest.csv"
    if not manifest_path.exists():
        raise SystemExit(
            f"Manifest not found: {manifest_path}. Run preprocess first:\n"
            "  python -m src.data.preprocess_video --config configs/training_config.yaml"
        )

    samples = load_manifest(manifest_path)
    val_ratio = float(cfg["training"].get("val_split", 0.2))
    n_val = max(1, int(len(samples) * val_ratio))
    n_train = len(samples) - n_val
    train_subs, val_subs = random_split(samples, [n_train, n_val], generator=torch.Generator().manual_seed(seed))

    train_ds = PetVideoDataset([samples[i] for i in train_subs.indices])
    val_ds = PetVideoDataset([samples[i] for i in val_subs.indices])

    batch_size = int(cfg["training"].get("batch_size", 4))
    num_workers = int(cfg["training"].get("num_workers", 2))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    model = build_model_from_config(cfg)
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"].get("learning_rate", 3e-4)),
        weight_decay=float(cfg["training"].get("weight_decay", 1e-4)),
    )
    criterion = nn.CrossEntropyLoss()

    epochs = int(cfg["training"].get("epochs", 10))
    patience = int(cfg["training"].get("early_stopping_patience", 5))
    model_path = Path(cfg["artifacts"]["model_path"])
    ensure_dir(model_path.parent)

    best_val_loss = float("inf")
    wait = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)
        logger.info("Epoch %d train loss: %.4f", epoch + 1, train_loss)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                val_loss += criterion(logits, y).item()
        val_loss /= len(val_loader)
        logger.info("Epoch %d val loss: %.4f", epoch + 1, val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            wait = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "epoch": epoch + 1,
                    "val_loss": val_loss,
                },
                model_path,
            )
            logger.info("Saved checkpoint to %s", model_path)
        else:
            wait += 1
            if wait >= patience:
                logger.info("Early stopping at epoch %d", epoch + 1)
                break

    logger.info("Training finished. Best model: %s", model_path)
