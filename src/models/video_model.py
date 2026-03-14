"""Video classification model: CNN frame encoder + temporal RNN + classifier."""

from __future__ import annotations

from typing import Dict, List, Literal

import torch
import torch.nn as nn
from torchvision import models

BackboneName = Literal["resnet18", "resnet34"]


def _get_backbone(name: BackboneName, pretrained: bool = True) -> nn.Module:
    if name == "resnet18":
        m = models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
    elif name == "resnet34":
        m = models.resnet34(weights="IMAGENET1K_V1" if pretrained else None)
    else:
        raise ValueError(f"Unknown backbone: {name}")
    # Remove FC so we get 512-dim (resnet18/34) feature per frame
    return nn.Sequential(*(list(m.children())[:-1]))


class PetActivityModel(nn.Module):
    """
    Pipeline: (B, T, C, H, W) -> CNN per frame -> (B, T, D) -> RNN -> FC -> (B, num_classes).
    """

    def __init__(
        self,
        num_classes: int,
        backbone: BackboneName = "resnet18",
        rnn_type: Literal["lstm", "gru"] = "lstm",
        rnn_hidden_size: int = 256,
        rnn_layers: int = 1,
        pretrained_backbone: bool = True,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.backbone_name = backbone
        feat_dim = 512  # resnet18/34 last conv output
        self.backbone = _get_backbone(backbone, pretrained=pretrained_backbone)
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.rnn: nn.LSTM | nn.GRU
        if rnn_type == "lstm":
            self.rnn = nn.LSTM(
                input_size=feat_dim,
                hidden_size=rnn_hidden_size,
                num_layers=rnn_layers,
                batch_first=True,
                bidirectional=False,
            )
            rnn_out = rnn_hidden_size
        else:
            self.rnn = nn.GRU(
                input_size=feat_dim,
                hidden_size=rnn_hidden_size,
                num_layers=rnn_layers,
                batch_first=True,
            )
            rnn_out = rnn_hidden_size

        self.classifier = nn.Sequential(
            nn.Linear(rnn_out, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C, H, W)
        B, T, C, H, W = x.shape
        x_flat = x.view(B * T, C, H, W)
        feats = self.backbone(x_flat)  # (B*T, 512, 1, 1)
        feats = feats.view(B, T, -1)  # (B, T, 512)

        if isinstance(self.rnn, nn.LSTM):
            out, _ = self.rnn(feats)
        else:
            out, _ = self.rnn(feats)
        # out: (B, T, hidden)
        last = out[:, -1, :]  # (B, hidden)
        logits = self.classifier(last)  # (B, num_classes)
        return logits


def build_model_from_config(config: Dict) -> PetActivityModel:
    t = config.get("training", {})
    return PetActivityModel(
        num_classes=len(config["data"]["classes"]),
        backbone=t.get("backbone", "resnet18"),
        rnn_type=t.get("rnn_type", "lstm"),
        rnn_hidden_size=int(t.get("rnn_hidden_size", 256)),
        rnn_layers=int(t.get("rnn_layers", 1)),
        pretrained_backbone=True,
        freeze_backbone=bool(t.get("freeze_backbone", False)),
    )
