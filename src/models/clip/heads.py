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
        if head not in ("linear", "mlp"):
            raise ValueError("head must be 'linear' or 'mlp'")
        if feature_mode not in ("projected", "cls", "mean", "rine"):
            raise ValueError("feature_mode must be projected, cls, mean, or rine")
        if feature_mode == "cls" and not -12 <= layer < 12:
            raise ValueError("layer must be between -12 and 11")
        if rine_dim <= 0 or (head == "mlp" and hidden_dim <= 0) or not 0 <= dropout < 1:
            raise ValueError("rine_dim and MLP hidden_dim must be positive; dropout must be in [0,1)")
        self.backbone = backbone if backbone is not None else CLIPBackbone(
            pretrained_path=pretrained_path,
            trainable=train_mode in ("partial", "full"),
            adapter_layers=adapter_layers if train_mode == "adapter" else None,
            adapter_dim=adapter_dim)
        self.train_mode = train_mode
        self.layer = layer
        self.feature_mode, self.head_type = feature_mode, head
        in_dim = 512 if feature_mode == "projected" else (768 if feature_mode in ("cls", "mean") else rine_dim)
        classifier = (nn.Linear(in_dim, 2) if head == "linear" else
                      nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 2)))
        self.rine = (RINEHead(input_dim=768, projection_dim=rine_dim, classifier=classifier)
                     if feature_mode == "rine" else None)
        self._classifier = None if self.rine is not None else classifier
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
            adapters = getattr(self.backbone, "adapters", None)
            if adapters is None or not len(adapters):
                raise ValueError("train_mode='adapter' requires at least one configured Adapter layer")
            for layer in adapters.values():
                for p in layer.parameters(): p.stop_gradient = False
        self.train()

    @property
    def classifier(self):
        """The active classification layer, owned by RINEHead for RINE models."""
        return self.rine.classifier if self.rine is not None else self._classifier

    def train(self, mode=True):
        """Keep frozen CLIP blocks in eval mode while trainable parts follow the model."""
        super().train(mode)
        if not mode:
            return self
        if self.train_mode in ("frozen", "adapter", "partial"):
            self.backbone.eval()
        if self.train_mode == "partial":
            for block in self.backbone.blocks[-2:]:
                block.train()
            for name in ("ln_post", "projection"):
                layer = getattr(self.backbone, name, None)
                if isinstance(layer, nn.Layer):
                    layer.train()
        elif self.train_mode == "adapter":
            for adapter in self.backbone.adapters.values():
                adapter.train()
        return self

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
            if self.feature_mode == "rine":
                logits, features, _ = self.rine(layers, return_features=True)
                return (logits, features) if return_features else logits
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
