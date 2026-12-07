# Adapted from PaddleClas release/2.6, Apache-2.0, PaddlePaddle Authors.
# See third_party/PaddleClas/NOTICE.md and LICENSE for the original source.
"""PaddleClas ResNet50_vd with original state-dict names and a two-logit head.

Only the ordinary classification path is retained. Theseus feature hooks,
alternative backbones and deployment-specific pooling wrappers are excluded.
"""
import math
from pathlib import Path

import paddle
from paddle import ParamAttr, nn


class ConvBNLayer(nn.Layer):
    def __init__(self, num_channels, num_filters, filter_size, stride=1,
                 is_vd_mode=False, act=None):
        super().__init__()
        self.is_vd_mode, self.act = is_vd_mode, act
        self.avg_pool = nn.AvgPool2D(2, stride=stride, padding="SAME", ceil_mode=True)
        self.conv = nn.Conv2D(num_channels, num_filters, filter_size,
            stride=1 if is_vd_mode else stride, padding=(filter_size - 1) // 2,
            weight_attr=ParamAttr(), bias_attr=False)
        self.bn = nn.BatchNorm(num_filters, param_attr=ParamAttr(), bias_attr=ParamAttr())
        self.relu = nn.ReLU()

    def forward(self, x):
        if self.is_vd_mode:
            x = self.avg_pool(x)
        x = self.bn(self.conv(x))
        return self.relu(x) if self.act else x


class BottleneckBlock(nn.Layer):
    def __init__(self, num_channels, num_filters, stride, shortcut=True, if_first=False):
        super().__init__()
        self.conv0 = ConvBNLayer(num_channels, num_filters, 1, act="relu")
        self.conv1 = ConvBNLayer(num_filters, num_filters, 3, stride, act="relu")
        self.conv2 = ConvBNLayer(num_filters, num_filters * 4, 1)
        if not shortcut:
            self.short = ConvBNLayer(num_channels, num_filters * 4, 1, stride,
                                     is_vd_mode=not if_first)
        self.shortcut, self.relu = shortcut, nn.ReLU()

    def forward(self, x):
        short = x if self.shortcut else self.short(x)
        return self.relu(self.conv2(self.conv1(self.conv0(x))) + short)


class ResNet50VD(nn.Layer):
    def __init__(self, num_classes=2):
        super().__init__()
        self.stem = nn.Sequential(ConvBNLayer(3, 32, 3, 2, act="relu"),
            ConvBNLayer(32, 32, 3, act="relu"), ConvBNLayer(32, 64, 3, act="relu"))
        self.max_pool = nn.MaxPool2D(3, stride=2, padding=1)
        blocks = []
        channels = [64, 256, 512, 1024]
        for stage, (count, filters) in enumerate(zip([3, 4, 6, 3], [64, 128, 256, 512])):
            for i in range(count):
                blocks.append(BottleneckBlock(
                    channels[stage] if i == 0 else filters * 4, filters,
                    stride=2 if stage > 0 and i == 0 else 1,
                    shortcut=i > 0, if_first=stage == 0 and i == 0))
        self.blocks = nn.Sequential(*blocks)
        self.avg_pool, self.flatten = nn.AdaptiveAvgPool2D(1), nn.Flatten()
        bound = 1.0 / math.sqrt(2048)
        self.fc = nn.Linear(2048, num_classes,
            weight_attr=ParamAttr(initializer=nn.initializer.Uniform(-bound, bound)))

    def forward_features(self, x):
        return self.flatten(self.avg_pool(self.blocks(self.max_pool(self.stem(x)))))

    def forward(self, x):
        return self.fc(self.forward_features(x))


def load_imagenet_backbone(model, path):
    """Reject missing/mismatched backbone tensors; skip only ImageNet's FC layer."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Public pretrained checkpoint missing: {path}. Run scripts/download_pretrained.py.")
    state = paddle.load(str(path))
    current = model.state_dict()
    backbone = {k: v for k, v in current.items() if not k.startswith("fc.")}
    missing = sorted(set(backbone) - set(state))
    unexpected = sorted(set(state) - set(current))
    mismatched = [k for k in backbone if k in state and list(state[k].shape) != list(backbone[k].shape)]
    if missing or unexpected or mismatched:
        raise ValueError(f"PaddleClas backbone incompatible: missing={missing[:8]}, unexpected={unexpected[:8]}, shapes={mismatched[:8]}")
    for k in backbone:
        current[k] = state[k]
    model.set_state_dict(current)
    return {"backbone_tensors_loaded": len(backbone), "head_reinitialized": ["fc.weight", "fc.bias"]}


def build_resnet50_vd(num_classes=2, pretrained=True, pretrained_path=None):
    model = ResNet50VD(num_classes)
    if pretrained is not False:
        path = pretrained_path or (pretrained if isinstance(pretrained, str) else
                                  "artifacts/pretrained/ResNet50_vd_pretrained.pdparams")
        model.pretrained_report = load_imagenet_backbone(model, path)
    return model

