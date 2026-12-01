"""Detection heads with the TinyJudge logits interface."""
import paddle
from paddle import nn
from paddle.nn import functional as F
from .backbone import CLIPBackbone
from .rine_head import RINEHead

REAL, FAKE = 0, 1

class CLIPDetector(nn.Layer):
    def __init__(self, backbone=None, head="linear", hidden_dim=256, dropout=0.2,
                 feature_mode="projected", rine_dim=256, train_mode="frozen",
                 pretrained_path=None, adapter_layers=None, adapter_dim=64, layer=-1):
        super().__init__()
        if train_mode not in ("frozen", "partial", "full", "adapter"):
            raise ValueError("train_mode must be frozen, partial, full, or adapter")
        if feature_mode not in ("projected", "cls", "mean", "rine"):
            raise ValueError("feature_mode must be projected, cls, mean, or rine")
        if feature_mode == "cls" and not -12 <= layer < 12:
            raise ValueError("layer must be between -12 and 11")
        self.backbone = backbone if backbone is not None else CLIPBackbone(
            pretrained_path=pretrained_path,
            trainable=train_mode in ("partial", "full"),
            adapter_layers=adapter_layers if train_mode == "adapter" else None,
            adapter_dim=adapter_dim)
        self.layer = layer
        self.feature_mode, self.head_type = feature_mode, head
        in_dim = 512 if feature_mode == "projected" else (768 if feature_mode in ("cls", "mean") else rine_dim)
        self.rine = RINEHead(input_dim=768, projection_dim=rine_dim) if feature_mode == "rine" else None
        self.classifier = (nn.Linear(in_dim, 2) if head == "linear" else
                           nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 2)))
        if train_mode == "frozen":
            for p in self.backbone.parameters(): p.stop_gradient = True
        elif train_mode == "partial":
            for p in self.backbone.parameters(): p.stop_gradient = True
            for block in self.backbone.blocks[-2:]:
                for p in block.parameters(): p.stop_gradient = False
            for name in ("ln_post", "projection"):
                layer_module = getattr(self.backbone, name, None)
                if isinstance(layer_module, nn.Layer):
                    for p in layer_module.parameters(): p.stop_gradient = False
        elif train_mode == "full":
            for p in self.backbone.parameters(): p.stop_gradient = False
        elif train_mode == "adapter":
            for p in self.backbone.parameters(): p.stop_gradient = True
            for layer in getattr(self.backbone, "adapters", {}).values():
                for p in layer.parameters(): p.stop_gradient = False

    def forward(self, images, return_features=False):
        frozen = all(p.stop_gradient for p in self.backbone.parameters())
        if self.feature_mode == "projected":
            if frozen:
                with paddle.no_grad(): features = self.backbone(images)
            else: features = self.backbone(images)
        else:
            if frozen:
                with paddle.no_grad(): _, layers = self.backbone(images, return_intermediate=True)
            else: _, layers = self.backbone(images, return_intermediate=True)
            if self.feature_mode == "rine": features = self.rine(layers)
            elif self.feature_mode == "cls": features = layers[:, self.layer, :] if hasattr(self, "layer") else layers[:, -1, :]
            else: features = layers.mean(axis=1)
        logits = self.classifier(features)
        return (logits, features) if return_features else logits

class LinearProbe(CLIPDetector):
    def __init__(self, backbone=None, **kwargs): super().__init__(backbone, head="linear", **kwargs)
class MLPProbe(CLIPDetector):
    def __init__(self, backbone=None, **kwargs): super().__init__(backbone, head="mlp", **kwargs)
class LayerwiseProbe(CLIPDetector):
    def __init__(self, backbone=None, layer=-1, **kwargs):
        super().__init__(backbone, feature_mode="cls", **kwargs); self.layer = layer
    def forward(self, images, return_features=False):
        return super().forward(images, return_features)

class MeanFusionProbe(CLIPDetector):
    def __init__(self, backbone=None, **kwargs): super().__init__(backbone, feature_mode="mean", **kwargs)
