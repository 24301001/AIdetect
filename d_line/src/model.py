"""Paddle-only MobileNetV3-Small factory for F03."""
from __future__ import annotations

import paddle
from paddle.vision.models import mobilenet_v3_small

from .common import model_size_mb, parameter_count


def build_model(num_classes: int = 2, pretrained: bool = True) -> paddle.nn.Layer:
    """ImageNet-pretrained MobileNetV3-Small with a fresh 2-class head."""
    model = mobilenet_v3_small(pretrained=bool(pretrained), num_classes=int(num_classes))
    return model


def summary(model: paddle.nn.Layer, input_size: int = 160) -> dict:
    return {
        "architecture": "MobileNetV3-Small",
        "framework": "PaddlePaddle",
        "num_classes": 2,
        "input_size": int(input_size),
        "parameters": parameter_count(model),
        "parameter_size_mb_fp32": round(model_size_mb(model), 3),
    }
