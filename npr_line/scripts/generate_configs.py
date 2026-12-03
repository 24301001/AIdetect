"""Generate deterministic YAML configs for N00–N12 (13 single-factor HPO & ablation runs)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import PROJECT_ROOT, write_yaml


BASE_CFG = {
    "dataset": "cifake_224",
    "arch": "npr_resnet50",
    "npr_mode": "nearest",
    "stem_mode": "standard",
    "pretrained": True,
    "input_size": 224,
    "train_per_class": 10000,  # 20,000 fixed balanced subset for fair fast HPO
    "val_per_class": None,     # full 9,870 val_select
    "epochs": 6,
    "patience": 4,
    "batch_size": 64,
    "eval_batch_size": 128,
    "optimizer": "AdamW",
    "lr": 0.0002,
    "weight_decay": 0.0001,
    "label_smoothing": 0.0,
    "scheduler": "cosine",
    "momentum": 0.9,
    "augmentation": "basic",
    "aug_prob": 0.3,
    "dropout": 0.0,
    "class_weight": True,
    "use_amp": True,
    "num_workers": 4,
    "seed": 42,
}

RUNS = [
    ("N00", "baseline: canonical NPR-ResNet50 (AdamW, lr=2e-4, BS=64)", {}),
    ("N01", "lower learning rate (lr=1e-4)", {"lr": 0.0001}),
    ("N02", "higher learning rate (lr=5e-4)", {"lr": 0.0005}),
    ("N03", "Adam optimizer (replacing AdamW)", {"optimizer": "Adam"}),
    ("N04", "SGD + momentum=0.9 (lr=1e-2)", {"optimizer": "SGD", "lr": 0.01, "momentum": 0.9}),
    ("N05", "smaller batch size (BS=32)", {"batch_size": 32}),
    ("N06", "larger batch size (BS=128)", {"batch_size": 128}),
    ("N07", "regularization (label_smoothing=0.05, wd=1e-3)", {"label_smoothing": 0.05, "weight_decay": 0.001}),
    ("N08", "NPR interpolation operator ablation (bilinear)", {"npr_mode": "bilinear"}),
    ("N09", "online JPEG+Blur degradation augmentation (p=0.3)", {"augmentation": "jpeg_blur", "aug_prob": 0.3}),
    ("N10", "architecture ablation 0: No-NPR RGB TruncResNet50", {"arch": "trunc_resnet50"}),
    ("N11", "architecture improvement 1: MS-NPR (multi-scale residual)", {"arch": "ms_npr_resnet50"}),
    ("N12", "architecture improvement 2: MS-NPR + HighFreqGate + ECA", {"arch": "ms_npr_eca_resnet50"}),
]


def main() -> None:
    cfg_dir = PROJECT_ROOT / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for rid, desc, overrides in RUNS:
        cfg = {**BASE_CFG, **overrides, "run_id": rid, "variable": desc}
        write_yaml(cfg_dir / f"{rid}.yaml", cfg)
    print(f"Generated {len(RUNS)} YAML configs in {cfg_dir}")


if __name__ == "__main__":
    main()
