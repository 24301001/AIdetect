"""Neighboring Pixel Relationships (NPR) operators and lightweight architectural blocks.

Reference:
  Chuangchuang Tan et al., "Rethinking the Up-Sampling Operations in CNN-based
  Generative Network for Generalizable Deepfake Detection", CVPR 2024.
"""
from __future__ import annotations

import math
import numpy as np
import paddle
import paddle.nn as nn
import paddle.nn.functional as F


def ensure_divisible_hw(x: paddle.Tensor, divisor: int = 2) -> paddle.Tensor:
    """Trim at most (divisor - 1) border pixels so H and W are divisible by divisor.

    Preserves the exact native pixel grid without introducing interpolation artifacts.
    """
    _, _, h, w = x.shape
    new_h = h - (h % divisor)
    new_w = w - (w % divisor)
    if new_h <= 0 or new_w <= 0:
        raise ValueError(f"Input spatial size ({h}, {w}) smaller than divisor {divisor}")
    if new_h != h or new_w != w:
        x = x[:, :, :new_h, :new_w]
    return x


def _interp(
    x: paddle.Tensor,
    *,
    size: list[int] | tuple[int, int] | None = None,
    scale_factor: float | None = None,
    mode: str = "nearest",
) -> paddle.Tensor:
    kwargs: dict = {"mode": mode}
    if size is not None:
        kwargs["size"] = list(size)
    else:
        kwargs["scale_factor"] = scale_factor
    if mode in ("bilinear", "bicubic"):
        kwargs["align_corners"] = False
    return F.interpolate(x, **kwargs)


class SingleScaleNPR(nn.Layer):
    """Standard CVPR 2024 NPR residual operator: x - Up(Down(x)).

    Args:
        mode: Interpolation mode, "nearest" (original paper) or "bilinear" (ablation).
        scale: Down/up-sampling factor (default 2).
    """

    def __init__(self, mode: str = "nearest", scale: int = 2) -> None:
        super().__init__()
        if mode not in ("nearest", "bilinear"):
            raise ValueError(f"Unsupported NPR mode: {mode}")
        self.mode = mode
        self.scale = int(scale)

    def forward(self, x: paddle.Tensor) -> paddle.Tensor:
        x = ensure_divisible_hw(x, self.scale)
        h, w = x.shape[2], x.shape[3]
        down = _interp(x, size=[h // self.scale, w // self.scale], mode=self.mode)
        up = _interp(down, size=[h, w], mode=self.mode)
        return x - up


class MultiScaleNPR(nn.Layer):
    """Structure Improvement 1 (MS-NPR): Multi-scale & multi-kernel NPR fusion frontend.

    Extracts three complementary local pixel-relationship residuals in parallel:
      1. 2x Nearest-Neighbor residual (classic periodic 2x2 upsampling trace)
      2. 2x Bilinear residual (smooth interpolation / bicubic / VAE decoder trace)
      3. 4x Nearest-Neighbor residual (broader 4x4 block & JPEG sub-block trace)

    Fuses the 9-channel residual stack via a lightweight depthwise-separable projection
    added with a learnable residual gate onto the canonical 2x Nearest NPR map so
    training starts stably from the standard NPR representation.
    """

    def __init__(self, in_channels: int = 3, hidden_channels: int = 18) -> None:
        super().__init__()
        self.npr_n2 = SingleScaleNPR(mode="nearest", scale=2)
        self.npr_b2 = SingleScaleNPR(mode="bilinear", scale=2)
        self.npr_n4 = SingleScaleNPR(mode="nearest", scale=4)

        self.fusion = nn.Sequential(
            nn.Conv2D(in_channels * 3, hidden_channels, kernel_size=1, bias_attr=False),
            nn.BatchNorm2D(hidden_channels),
            nn.ReLU(),
            nn.Conv2D(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                padding=1,
                groups=hidden_channels,
                bias_attr=False,
            ),
            nn.BatchNorm2D(hidden_channels),
            nn.ReLU(),
            nn.Conv2D(hidden_channels, in_channels, kernel_size=1, bias_attr=False),
            nn.BatchNorm2D(in_channels),
        )
        # Learnable residual scaling initialized gently so early epochs stay close to canonical NPR
        self.alpha = self.create_parameter(
            shape=[1, in_channels, 1, 1],
            default_initializer=nn.initializer.Constant(0.2),
        )

    def forward(self, x: paddle.Tensor) -> paddle.Tensor:
        x = ensure_divisible_hw(x, 4)
        r_n2 = self.npr_n2(x)
        r_b2 = self.npr_b2(x)
        r_n4 = self.npr_n4(x)
        stacked = paddle.concat([r_n2, r_b2, r_n4], axis=1)
        fused = self.fusion(stacked)
        return r_n2 + self.alpha * fused


class HighFreqGatedSkip(nn.Layer):
    """Lightweight learnable Laplacian high-pass branch with sigmoid gating.

    Provides subtle edge/high-frequency contrast resilience when aggressive JPEG
    compression or Gaussian blur attenuates pure 2x pixel-neighborhood residuals.
    """

    def __init__(self, channels: int = 3) -> None:
        super().__init__()
        self.channels = channels
        self.hp_conv = nn.Conv2D(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            groups=channels,
            bias_attr=False,
        )
        # Initialize as discrete 8-neighbor Laplacian residual kernel
        kernel = np.array(
            [[-1.0, -1.0, -1.0], [-1.0, 8.0, -1.0], [-1.0, -1.0, -1.0]],
            dtype=np.float32,
        ) / 8.0
        weight = np.repeat(kernel[None, None, :, :], channels, axis=0)
        self.hp_conv.weight.set_value(weight)
        self.bn = nn.BatchNorm2D(channels)
        # Initialized at logit -2.2 => sigmoid(-2.2) ≈ 0.10 gentle contribution
        self.gate_logit = self.create_parameter(
            shape=[1, channels, 1, 1],
            default_initializer=nn.initializer.Constant(-2.2),
        )

    def forward(self, raw_x: paddle.Tensor, npr_feat: paddle.Tensor) -> paddle.Tensor:
        raw_x = raw_x[:, :, : npr_feat.shape[2], : npr_feat.shape[3]]
        hf = self.bn(self.hp_conv(raw_x))
        gate = F.sigmoid(self.gate_logit)
        return npr_feat + gate * hf


class ECABlock(nn.Layer):
    """Efficient Channel Attention (Wang et al., CVPR 2020).

    Applies 1D local cross-channel convolution without dimensionality reduction,
    adding only k_size learnable parameters per stage.
    """

    def __init__(self, channels: int, gamma: int = 2, b: int = 1) -> None:
        super().__init__()
        t = int(abs((math.log2(channels) + b) / gamma))
        k_size = t if t % 2 == 1 else t + 1
        k_size = max(3, k_size)
        self.avg_pool = nn.AdaptiveAvgPool2D(1)
        self.conv = nn.Conv1D(
            1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias_attr=False
        )

    def forward(self, x: paddle.Tensor) -> paddle.Tensor:
        y = self.avg_pool(x)  # [B, C, 1, 1]
        y = paddle.squeeze(y, axis=-1).transpose([0, 2, 1])  # [B, 1, C]
        y = self.conv(y)
        y = F.sigmoid(y).transpose([0, 2, 1]).unsqueeze(-1)  # [B, C, 1, 1]
        return x * y
