"""Offline PaddlePaddle CLIP ViT-B/16 vision encoder."""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import paddle
from paddle import nn
import paddle.nn.functional as F


class QuickGELU(nn.Layer):
    """Activation used by the original OpenAI CLIP ViT feed-forward blocks."""
    def forward(self, x: paddle.Tensor) -> paddle.Tensor:
        return x * F.sigmoid(1.702 * x)


class TransformerBlock(nn.Layer):
    def __init__(self, width: int = 768, heads: int = 12):
        super().__init__()
        self.ln_1 = nn.LayerNorm(width)
        self.attn = nn.MultiHeadAttention(width, heads)
        self.ln_2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, width * 4), QuickGELU(), nn.Linear(width * 4, width))

    def forward(self, x: paddle.Tensor) -> paddle.Tensor:
        y = self.ln_1(x)
        x = x + self.attn(y, y, y)
        return x + self.mlp(self.ln_2(x))


class CLIPBackbone(nn.Layer):
    """CLIP-shaped ViT-B/16. Local checkpoints must match this Paddle state dict."""
    def __init__(self, pretrained_path: Optional[str] = None, trainable: bool = False,
                 adapter_layers: Optional[List[int]] = None, adapter_dim: int = 64,
                 image_size: int = 224):
        super().__init__()
        if image_size <= 0 or image_size % 16:
            raise ValueError("image_size must be a positive multiple of patch size 16")
        if adapter_dim <= 0:
            raise ValueError("adapter_dim must be positive")
        if any(layer < 0 or layer >= 12 for layer in (adapter_layers or [])):
            raise ValueError("adapter_layers must contain indices from 0 through 11")
        self.conv1 = nn.Conv2D(3, 768, 16, stride=16, bias_attr=False)
        self.class_embedding = self.create_parameter([1, 1, 768])
        self.image_size = image_size
        self.grid_size = image_size // 16
        self.positional_embedding = self.create_parameter([1, self.grid_size * self.grid_size + 1, 768])
        self.ln_pre = nn.LayerNorm(768)
        self.blocks = nn.LayerList([TransformerBlock() for _ in range(12)])
        self.adapters = nn.LayerDict({"layer_{}".format(i): Adapter(768, adapter_dim) for i in (adapter_layers or [])})
        self.ln_post = nn.LayerNorm(768)
        self.projection = self.create_parameter([768, 512])
        if pretrained_path:
            if not os.path.isfile(pretrained_path):
                raise FileNotFoundError("Local Paddle CLIP checkpoint not found: {}. Supply a converted ViT-B/16 state dict.".format(pretrained_path))
            state = paddle.load(pretrained_path)
            if "state_dict" in state:
                state = state["state_dict"]
            if "model" in state and isinstance(state["model"], dict):
                state = state["model"]
            expected = self.state_dict()
            expected_keys, actual_keys = set(expected), set(state)
            missing = sorted(expected_keys - actual_keys)
            adapter_missing = [key for key in missing if key.startswith("adapters.")]
            required_missing = [key for key in missing if not key.startswith("adapters.")]
            unexpected = sorted(actual_keys - expected_keys)
            shape_mismatches = {
                key: (list(state[key].shape), list(expected[key].shape))
                for key in sorted(expected_keys & actual_keys)
                if list(state[key].shape) != list(expected[key].shape)
            }
            if required_missing or unexpected or shape_mismatches:
                raise ValueError(
                    "Checkpoint mismatch. Missing={}, unexpected={}, shape_mismatches={}".format(
                        required_missing, unexpected, shape_mismatches
                    )
                )
            if adapter_missing:
                state = dict(state)
                for key in adapter_missing:
                    state[key] = expected[key]
            self.set_state_dict(state, use_structured_name=True)
        self.train() if trainable else self.eval()
        if not trainable:
            for p in self.parameters():
                p.stop_gradient = True

    def forward(self, images: paddle.Tensor, return_intermediate: bool = False):
        if images.shape[1] != 3 or images.shape[2] != self.image_size or images.shape[3] != self.image_size:
            raise ValueError("Expected images shaped [B,3,{0},{0}], got {1}".format(self.image_size, list(images.shape)))
        x = self.conv1(images).flatten(2).transpose([0, 2, 1])
        x = paddle.concat([self.class_embedding.expand([x.shape[0], 1, 768]), x], axis=1)
        x = self.ln_pre(x + self.positional_embedding)
        features = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            adapter_key = "layer_{}".format(i)
            if adapter_key in self.adapters:
                x = self.adapters[adapter_key](x)
            features.append(x[:, 0, :])
        cls = self.ln_post(x[:, 0, :])
        projected = F.normalize(paddle.matmul(cls, self.projection), axis=-1)
        if return_intermediate:
            return projected, paddle.stack(features, axis=1)
        return projected

    def parameter_groups(self, head: nn.Layer, backbone_lr: float, head_lr: float):
        return [{"params": [p for p in self.parameters() if not p.stop_gradient], "learning_rate": backbone_lr},
                {"params": [p for p in head.parameters() if not p.stop_gradient], "learning_rate": head_lr}]


class Adapter(nn.Layer):
    def __init__(self, width: int = 768, bottleneck: int = 64):
        super().__init__()
        self.down = nn.Linear(width, bottleneck)
        self.up = nn.Linear(bottleneck, width)
        nn.initializer.Constant(0.0)(self.up.weight)
        nn.initializer.Constant(0.0)(self.up.bias)

    def forward(self, x):
        return x + self.up(F.gelu(self.down(x)))


class TinyVisionBackbone(nn.Layer):
    """Injectable small backend for shape/gradient tests; never loads a real model."""
    def __init__(self, input_dim: int = 12, width: int = 768, projection_dim: int = 512,
                 adapter_layers: Optional[List[int]] = None, adapter_dim: int = 32):
        super().__init__()
        if any(layer < 0 or layer >= 12 for layer in (adapter_layers or [])):
            raise ValueError("adapter_layers must contain indices from 0 through 11")
        self.input_projection = nn.Linear(input_dim, width)
        self.blocks = nn.LayerList([
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU())
            for _ in range(12)
        ])
        self.ln_post = nn.LayerNorm(width)
        self.projection = nn.Linear(width, projection_dim)
        self.width, self.projection_dim = width, projection_dim
        self.adapters = nn.LayerDict({"layer_{}".format(i): Adapter(width, adapter_dim)
                                      for i in (adapter_layers or [])})

    def forward(self, images, return_intermediate=False):
        b = images.shape[0]
        v = images.reshape([b, -1])
        v = F.pad(v, [0, max(0, 12-v.shape[1])])[:, :12]
        x = self.input_projection(v)
        layers = []
        for index, block in enumerate(self.blocks):
            x = x + block(x)
            key = "layer_{}".format(index)
            if key in self.adapters:
                x = self.adapters[key](x)
            layers.append(x)
        layers = paddle.stack(layers, axis=1)
        feat = F.normalize(self.projection(self.ln_post(x)), axis=-1)
        return (feat, layers) if return_intermediate else feat

    def parameter_groups(self, head: nn.Layer, backbone_lr: float, head_lr: float):
        return [{"params": [p for p in self.parameters() if not p.stop_gradient], "learning_rate": backbone_lr},
                {"params": [p for p in head.parameters() if not p.stop_gradient], "learning_rate": head_lr}]
