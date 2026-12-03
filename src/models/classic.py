"""TinyJudge C 任务：经典 CNN 模型定义与统一构建接口。

当前环境 ppcls 不可用（pip 版 paddleclas 不含训练底层模块），
降级使用 paddle.vision.models（PaddlePaddle 3.3.1 内置）。
后续接 PaddleClas 预训练权重时，只需替换 _build 内部实现，
对外接口 build_model() 不变。
"""
import paddle
from paddle.vision import models as pv_models

# model_id -> paddle.vision.models 中的工厂函数名
MODEL_CONFIGS = {
    "F01": "vgg16",     # VGG16
    "F01_VGG11": "vgg11",  # VGG11（文档允许的可选替代）
    "F02": "resnet18",  # ResNet18
}


def _build(factory, num_classes: int) -> paddle.nn.Layer:
    """兼容不同 paddle 版本的分类数参数名（num_classes / class_num）。"""
    try:
        return factory(num_classes=num_classes)
    except TypeError:
        return factory(class_num=num_classes)


def build_model(model_id: str, num_classes: int = 2) -> paddle.nn.Layer:
    """按统一的 model_id 构建模型，前向输出 logits [N, num_classes]。"""
    if model_id not in MODEL_CONFIGS:
        raise ValueError(
            f"Unknown model_id: {model_id}. Available: {list(MODEL_CONFIGS)}"
        )
    factory = getattr(pv_models, MODEL_CONFIGS[model_id])
    return _build(factory, num_classes)


def count_params(model: paddle.nn.Layer) -> int:
    """统计参数量，供后面的 network_table 使用。"""
    # paddle 3.x 的 numel() 返回 Tensor，sum 后仍是 Tensor，需显式转 int
    total = sum(int(p.numel()) for p in model.parameters())
    return int(total)
