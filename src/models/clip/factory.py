"""Build a detector and Paddle AdamW from a YAML experiment config."""
from pathlib import Path
import yaml
import paddle
from .heads import CLIPDetector, LayerwiseProbe

def build_experiment(config_path, backbone=None):
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    model_name = config.get("model", "linear")
    options = dict(backbone=backbone,
                   train_mode=config.get("train_mode", "frozen"),
                   pretrained_path=config.get("pretrained_path"),
                   adapter_layers=config.get("adapter_layers"),
                   adapter_dim=config.get("adapter_dim", 64),
                   hidden_dim=config.get("hidden_dim", 256),
                   dropout=config.get("dropout", 0.2),
                   rine_dim=config.get("projection_dim", 256))
    if model_name == "layerwise":
        model = LayerwiseProbe(layer=config.get("layer", -1), **options)
    else:
        modes = {"linear": "projected", "mlp": "projected", "mean_fusion": "mean",
                 "rine": "rine", "adapter": "projected"}
        if model_name not in modes:
            raise ValueError("Unsupported CLIP model: {}".format(model_name))
        model = CLIPDetector(head="mlp" if model_name == "mlp" else "linear",
                             feature_mode=modes[model_name], **options)
    groups = model.backbone.parameter_groups(model.classifier,
                    config.get("backbone_lr", 1e-5), config.get("head_lr", 1e-3))
    if model.rine is not None:
        classifier_parameters = {id(p) for p in model.classifier.parameters()}
        groups.append({"params": [p for p in model.rine.parameters()
                                   if not p.stop_gradient and id(p) not in classifier_parameters],
                       "learning_rate": config.get("head_lr", 1e-3)})
    groups = [group for group in groups if group["params"]]
    if not any(group["params"] for group in groups):
        groups = [{"params": [p for p in model.parameters() if not p.stop_gradient],
                   "learning_rate": config.get("head_lr", 1e-3)}]
    optimizer = paddle.optimizer.AdamW(learning_rate=1.0,
                    parameters=groups, weight_decay=config.get("weight_decay", 0.01))
    return model, optimizer, config
