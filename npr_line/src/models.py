"""NPR model family built on truncated PaddlePaddle ResNet-50 (layer1 + layer2).

All models strictly conform to the TinyJudge interface:
  Input:  images [B, 3, H, W] (float32, ImageNet-normalized RGB)
  Output: logits [B, 2]       (raw logits; index 0=REAL, index 1=FAKE)

Supported architectures:
  - trunc_resnet50      (Arch-0): No-NPR RGB baseline (truncated ResNet-50)
  - npr_resnet50        (Arch-1): Canonical CVPR 2024 NPR + truncated ResNet-50
  - ms_npr_resnet50     (Arch-2): Improvement 1 — Multi-Scale NPR frontend
  - ms_npr_eca_resnet50 (Arch-3): Improvement 2 — MS-NPR + HighFreqGatedSkip + ECA
"""
from __future__ import annotations

from typing import Any

import paddle
import paddle.nn as nn
from paddle.vision.models import resnet50

from .npr_ops import ECABlock, HighFreqGatedSkip, MultiScaleNPR, SingleScaleNPR

VALID_ARCHS = (
    "trunc_resnet50",
    "npr_resnet50",
    "ms_npr_resnet50",
    "ms_npr_eca_resnet50",
)


class NPRDetector(nn.Layer):
    """Unified NPR detector supporting Arch-0 through Arch-3 and 224 / native-32 stems."""

    def __init__(
        self,
        arch: str = "npr_resnet50",
        num_classes: int = 2,
        pretrained: bool = True,
        npr_mode: str = "nearest",
        stem_mode: str = "standard",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if arch not in VALID_ARCHS:
            raise ValueError(f"Unknown arch '{arch}'. Expected one of {VALID_ARCHS}")
        if stem_mode not in ("standard", "native32"):
            raise ValueError(f"Unknown stem_mode '{stem_mode}'. Expected 'standard' or 'native32'")

        self.arch = arch
        self.num_classes = int(num_classes)
        self.npr_mode = npr_mode
        self.stem_mode = stem_mode

        # Frontend residual extraction
        if arch == "trunc_resnet50":
            self.frontend: nn.Layer | None = None
            self.hf_skip: nn.Layer | None = None
        elif arch == "npr_resnet50":
            self.frontend = SingleScaleNPR(mode=npr_mode, scale=2)
            self.hf_skip = None
        elif arch == "ms_npr_resnet50":
            self.frontend = MultiScaleNPR(in_channels=3, hidden_channels=18)
            self.hf_skip = None
        elif arch == "ms_npr_eca_resnet50":
            self.frontend = MultiScaleNPR(in_channels=3, hidden_channels=18)
            self.hf_skip = HighFreqGatedSkip(channels=3)

        # Truncated ResNet-50 backbone (conv1 -> layer1 -> layer2, ~1.44M params)
        backbone = resnet50(pretrained=pretrained)
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        if stem_mode == "native32":
            # Preserve pretrained conv1 weights while avoiding aggressive early 4x downsampling on 32x32 images
            self.conv1._stride = [1, 1]
            self.maxpool: nn.Layer = nn.Identity()
        else:
            self.maxpool = backbone.maxpool

        self.layer1 = backbone.layer1  # out_channels = 256
        self.layer2 = backbone.layer2  # out_channels = 512

        self.use_eca = arch == "ms_npr_eca_resnet50"
        if self.use_eca:
            self.eca1: nn.Layer = ECABlock(256)
            self.eca2: nn.Layer = ECABlock(512)
        else:
            self.eca1 = nn.Identity()
            self.eca2 = nn.Identity()

        self.avgpool = nn.AdaptiveAvgPool2D((1, 1))
        self.dropout = nn.Dropout(p=float(dropout)) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(512, self.num_classes)

    def extract_frontend(self, x: paddle.Tensor) -> paddle.Tensor:
        """Compute the NPR residual map before entering the ResNet stem."""
        if self.frontend is None:
            return x
        feat = self.frontend(x)
        if self.hf_skip is not None:
            feat = self.hf_skip(x, feat)
        return feat

    def forward(
        self,
        x: paddle.Tensor,
        return_features: bool = False,
    ) -> paddle.Tensor | tuple[paddle.Tensor, paddle.Tensor]:
        feat_in = self.extract_frontend(x)
        h = self.conv1(feat_in)
        h = self.bn1(h)
        h = self.relu(h)
        h = self.maxpool(h)

        h = self.layer1(h)
        h = self.eca1(h)
        h = self.layer2(h)
        h = self.eca2(h)

        pooled = self.avgpool(h)
        emb = paddle.flatten(pooled, 1)
        logits = self.fc(self.dropout(emb))
        if return_features:
            return logits, emb
        return logits


def build_model(
    arch: str = "npr_resnet50",
    num_classes: int = 2,
    pretrained: bool = True,
    npr_mode: str = "nearest",
    stem_mode: str = "standard",
    dropout: float = 0.0,
) -> NPRDetector:
    return NPRDetector(
        arch=arch,
        num_classes=num_classes,
        pretrained=pretrained,
        npr_mode=npr_mode,
        stem_mode=stem_mode,
        dropout=dropout,
    )


def describe_architecture(model: NPRDetector) -> dict[str, Any]:
    total_params = int(sum(int(p.size) for p in model.parameters()))
    frontend_params = (
        int(sum(int(p.size) for p in model.frontend.parameters()))
        if model.frontend is not None
        else 0
    )
    if model.hf_skip is not None:
        frontend_params += int(sum(int(p.size) for p in model.hf_skip.parameters()))
    eca_params = (
        int(sum(int(p.size) for p in model.eca1.parameters()))
        + int(sum(int(p.size) for p in model.eca2.parameters()))
        if model.use_eca
        else 0
    )
    return {
        "arch": model.arch,
        "npr_mode": model.npr_mode,
        "stem_mode": model.stem_mode,
        "total_params": total_params,
        "frontend_extra_params": frontend_params,
        "eca_extra_params": eca_params,
        "fp32_size_mb": round(total_params * 4.0 / (1024.0 * 1024.0), 4),
    }
