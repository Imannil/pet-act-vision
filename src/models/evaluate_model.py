"""Evaluation: accuracy, precision, recall, F1, confusion matrix plot."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

from src.data.dataset import load_manifest, PetVideoDataset
from src.models.video_model import build_model_from_config
from src.utils import load_config, load_json, resolve_device

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to configs/training_config.yaml")
    ap.add_argument("--checkpoint", default=None, help="Override model path (default: from config)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(cfg["training"].get("device", "auto"))
    model_path = Path(args.checkpoint or cfg["artifacts"]["model_path"])
    if not model_path.exists():
        raise SystemExit(f"Model not found: {model_path}. Train first.")

    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    model = build_model_from_config(ckpt.get("config", cfg))
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()

    processed_dir = Path(cfg["data"]["processed_dir"])
    manifest_path = processed_dir / "manifest.csv"
    if not manifest_path.exists():
        raise SystemExit(f"Manifest not found: {manifest_path}")
    samples = load_manifest(manifest_path)
    dataset = PetVideoDataset(samples)

    label_map_path = Path(cfg["artifacts"]["label_map_path"])
    if label_map_path.exists():
        class_to_idx = load_json(label_map_path)
        idx_to_class = {int(v): k for k, v in class_to_idx.items()}
    else:
        classes = cfg["data"]["classes"]
        idx_to_class = {i: c for i, c in enumerate(classes)}

    loader = torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)
    all_preds: list[int] = []
    all_labels: list[int] = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            pred = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(pred.tolist())
            all_labels.extend(y.numpy().tolist())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    logger.info("Accuracy:  %.4f", acc)
    logger.info("Precision: %.4f", prec)
    logger.info("Recall:    %.4f", rec)
    logger.info("F1:        %.4f", f1)

    out_path = Path(cfg["artifacts"]["confusion_matrix_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_classes = len(idx_to_class)
    labels = [idx_to_class.get(i, str(i)) for i in range(n_classes)]
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar()
    plt.xticks(np.arange(n_classes), labels, rotation=45, ha="right")
    plt.yticks(np.arange(n_classes), labels)
    for i in range(n_classes):
        for j in range(n_classes):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    logger.info("Confusion matrix saved to %s", out_path)
