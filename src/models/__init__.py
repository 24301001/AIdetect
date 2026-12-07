def build_model(model_id="ResNet50_vd", num_classes=2, pretrained=True, **kwargs):
    """Team contract: returns a Paddle layer whose logits have shape [N, 2]."""
    if model_id.lower() not in ("resnet50_vd", "f04", "f05"):
        raise ValueError(f"E module does not implement {model_id}")
    from .strong import build_resnet50_vd
    return build_resnet50_vd(num_classes=num_classes, pretrained=pretrained, **kwargs)

