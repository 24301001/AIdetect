"""RINE-inspired layer projection and channel-wise importance fusion."""
import paddle
from paddle import nn
from paddle.nn import functional as F
class RINEHead(nn.Layer):
    def __init__(self, input_dim=768, projection_dim=256, num_layers=12, num_classes=2,
                 classifier=None):
        super().__init__()
        self.projections = nn.LayerList([nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, projection_dim), nn.GELU()) for _ in range(num_layers)])
        self.importance = nn.Linear(input_dim, projection_dim)
        self.classifier = classifier if classifier is not None else nn.Linear(projection_dim, num_classes)
    def forward(self, layers, return_features=False):
        projected = paddle.stack([p(layers[:, i, :]) for i, p in enumerate(self.projections)], axis=1)
        weights = F.softmax(self.importance(layers), axis=1)
        fused = (projected * weights).sum(axis=1)
        return (self.classifier(fused), fused, weights) if return_features else fused
