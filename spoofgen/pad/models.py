"""Presentation attack detectors (Section IV-B; Supplementary Section S-III).

- MoSFPAD-inspired detector (Rai et al., 2025): ImageNet-pretrained MobileNetV1 (timm `mobilenetv1_100`), three
  fully connected layers (512, 512, 256, ReLU) and a linear output trained with the hinge loss of a support vector
  classifier.
- ResNet-50 (the detector used by Abbas et al.), ImageNet-pretrained, with a one-logit linear output; global average
  pooling is written as a mean so that its backward pass is deterministic on CUDA.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MoSFPAD(nn.Module):
    def __init__(self, pretrained: bool = True, num_classes: int = 1):
        super().__init__()
        import timm
        self.model = timm.create_model("mobilenetv1_100", pretrained=pretrained)
        in_features = self.model.classifier.in_features
        self.model.classifier = nn.Identity()
        self.fc = nn.Sequential(
            nn.Linear(in_features, 512), nn.ReLU(inplace=True),
            nn.Linear(512, 512), nn.ReLU(inplace=True),
            nn.Linear(512, 256), nn.ReLU(inplace=True),
        )
        self.svc = nn.Linear(256, num_classes)

    def forward(self, x):
        return self.svc(self.fc(self.model(x)))


class _SpatialMean(nn.Module):
    def forward(self, x):
        return x.mean((2, 3), keepdim=True)


def resnet50(pretrained: bool = True) -> nn.Module:
    import torchvision
    m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
    m.avgpool = _SpatialMean()
    m.fc = nn.Linear(m.fc.in_features, 1)
    return m


def build_detector(backbone: str = "mosfpad", pretrained: bool = True) -> nn.Module:
    if backbone == "mosfpad":
        return MoSFPAD(pretrained=pretrained, num_classes=1)
    if backbone == "resnet50":
        return resnet50(pretrained)
    raise ValueError(f"unknown backbone {backbone!r}")


def hinge(logit: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Hinge loss of a support vector classifier (C = 1); y in {0 = bona fide, 1 = spoof}."""
    return torch.relu(1 - (y.float() * 2 - 1) * logit).mean()
