"""TinyJudge C 任务：CPU 降预算统一配置（文档 5.1 + CPU 实测校准）。

GPU（AI Studio）迁移时只改这里的字段：input_size 恢复 224、
train_per_class / val_per_class 置 None（全量）、epochs 调大，其余接口不变。
"""
import os

# 数据根目录（prepare_data.py 的 --out）
DATA_ROOT = os.environ.get("TINYJUDGE_DATA", os.path.join("data", "cifake_224"))

CPU_BUDGET = {
    # 模型与输入
    "model_id": "F02",          # F01=VGG16 / F01_VGG11=VGG11 / F02=ResNet18
    "input_size": 224,          # 文档统一输入；CIFAKE 为 32x32 放大图
    "cache_size": None,         # 预缓存尺寸（如 176）；None 表示实时 Resize
    # 数据预算（每类张数；None=全量）
    "train_per_class": 3000,    # CPU 实测 6000 张 x 4 epoch 约 2-3 小时
    "val_per_class": 800,       # 只用 val_select
    "use_aug": True,            # 训练用随机水平翻转（无增强 baseline 设 False）
    "strict_count": False,      # True 时数量与 README 不符直接报错
    # 训练超参（文档 5.1 统一初始配置）
    "epochs": 4,
    "batch_size": 32,
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "optimizer": "adamw",
    "seed": 42,
    "threshold": 0.5,           # 固定阈值；校准留给 F 角色（val_calib）
    # 工程参数
    "num_workers": 0,           # Windows CPU 下多进程开销大，默认 0
    "threads": 8,               # paddle/OMP 线程数；实测 16 线程在本机病态，8 为最优
    "device": "cpu",
    # 数据口径（文档 4.2：只用 val_select 选优，不碰 calib/policy/official_test）
    "val_split": "val_select",
}


def merged(overrides=None):
    config = dict(CPU_BUDGET)
    config["data_root"] = DATA_ROOT
    if overrides:
        config.update({k: v for k, v in overrides.items() if v is not None})
    return config
