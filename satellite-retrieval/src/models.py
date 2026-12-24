"""Two explainable retrieval models: ImageNet ResNet18 and a paired CNN."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from src.config import EMBED_DIM


class ResNet18Baseline(nn.Module):
    """ImageNet ResNet18 feature baseline (512-D), without task-specific training."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        backbone.fc = nn.Identity()
        self.backbone = backbone

    def forward(self, image):
        return F.normalize(self.backbone(image), dim=1)


class SmallEncoder(nn.Module):
    """Small CNN suitable for 32x32 patches and arbitrary sensor channel counts."""

    def __init__(self, input_channels: int, output_dim: int = EMBED_DIM):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(96), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(96, output_dim),
        )

    def forward(self, x):
        return F.normalize(self.features(x), dim=1)


class MultiModalContrastiveCNN(nn.Module):
    """Independent modality CNNs trained into a shared 128-D embedding space."""

    def __init__(self, embedding_dim: int = EMBED_DIM):
        super().__init__()
        self.encoders = nn.ModuleDict({
            "optical": SmallEncoder(3, embedding_dim),
            "sar": SmallEncoder(2, embedding_dim),
            "multispectral": SmallEncoder(10, embedding_dim),
        })

    def forward(self, image, modality: str):
        if modality not in self.encoders:
            raise ValueError(f"Unknown modality: {modality}")
        return self.encoders[modality](image)


def paired_info_nce(embeddings: dict[str, torch.Tensor], labels: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """Symmetric paired InfoNCE; same-label non-pairs are excluded as negatives."""
    losses = []
    modalities = list(embeddings)
    for left_i in range(len(modalities)):
        for right_i in range(left_i + 1, len(modalities)):
            left, right = embeddings[modalities[left_i]], embeddings[modalities[right_i]]
            logits = left @ right.T / temperature
            positive = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
            same_class = labels[:, None].eq(labels[None, :])
            allowed = positive | ~same_class
            logits = logits.masked_fill(~allowed, -1e4)
            targets = torch.arange(len(labels), device=labels.device)
            losses.extend([F.cross_entropy(logits, targets), F.cross_entropy(logits.T, targets)])
    return torch.stack(losses).mean()

