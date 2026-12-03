"""TinyJudge C 任务：实验主入口（训练 + 统一评估 + 完整交付物落盘）。

用法（项目根目录，tinyjudge 环境）：
    python src/train/run_experiment.py --model F02                 # 默认 CPU 预算
    python src/train/run_experiment.py --model F01_VGG11 --epochs 3
    python src/train/run_experiment.py --model F02 --train-per-class 300
    python src/train/run_experiment.py --model F02 --no-aug        # 无增强 baseline

每个实验在 experiments/{model_id}/ 下产出：
    config.json            本次运行完整配置（可复现）
    result/history.csv     逐 epoch 训练记录（对标 yolov5 results.csv）
    result/…               metrics_summary.json / .csv、predictions.npz、train_log
    figures/results.png    loss/acc/F1 曲线
    weights/best.pdparams  val_select 上最优 checkpoint（含恢复训练所需状态）
    weights/last.pdparams  最后一个 epoch checkpoint（恢复训练用）
    figures/*.png          confusion_matrix / ROC / PR / F1 / P / R 曲线
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# paddle 3.x 无 set_num_threads 接口，线程数只能靠环境变量控制，
# 且必须在 import paddle 之前设置（否则线程池已按默认初始化，设置无效）。
from config_cpu import merged as _merged

_THREADS = _merged()["threads"]
os.environ.setdefault("OMP_NUM_THREADS", str(_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(_THREADS))
os.environ.setdefault("CPU_NUM", "1")

import paddle

from models.classic import build_model, count_params
from data.dataloaders import build_dataloader
from eval.metrics import binary_metrics, format_metrics
from eval.evaluate import save_report
from config_cpu import merged
from train import Trainer, save_checkpoint, load_checkpoint


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    paddle.seed(seed)


def build_optimizer(name, lr, weight_decay, parameters):
    if name == "adamw":
        return paddle.optimizer.AdamW(
            learning_rate=lr, weight_decay=weight_decay, parameters=parameters
        )
    if name == "adam":
        return paddle.optimizer.Adam(
            learning_rate=lr, weight_decay=weight_decay, parameters=parameters
        )
    if name == "sgd":
        return paddle.optimizer.Momentum(
            learning_rate=lr, weight_decay=weight_decay,
            momentum=0.9, parameters=parameters,
        )
    raise ValueError(f"Unknown optimizer: {name}")


def main():
    parser = argparse.ArgumentParser(description="TinyJudge C 实验入口")
    parser.add_argument("--model", default=None, choices=["F01", "F01_VGG11", "F02"])
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--train-per-class", type=int, default=None)
    parser.add_argument("--val-per-class", type=int, default=None)
    parser.add_argument("--input-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--no-aug", action="store_true", help="无增强 baseline")
    parser.add_argument("--optimizer", default=None,
                        choices=["adamw", "adam", "sgd"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resume", default=None,
                        help="从指定 checkpoint 恢复训练")
    args = parser.parse_args()

    config = merged({
        "model_id": args.model,
        "data_root": args.data_root,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "train_per_class": args.train_per_class,
        "val_per_class": args.val_per_class,
        "input_size": args.input_size,
        "num_workers": args.num_workers,
        "use_aug": False if args.no_aug else None,
        "optimizer": args.optimizer,
        "seed": args.seed,
    })
    set_seed(config["seed"])
    paddle.set_device(config["device"])
    # 线程环境变量已在文件顶部、import paddle 之前设置，此处无需再设

    run_dir = os.path.join("experiments", config["model_id"])
    weights_dir = os.path.join(run_dir, "weights")
    os.makedirs(weights_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    print(f"[run] config saved to {os.path.join(run_dir, 'config.json')}")

    # ---- 数据 ----
    train_loader = build_dataloader(
        config["data_root"], "train",
        batch_size=config["batch_size"], num_workers=config["num_workers"],
        input_size=config["input_size"], cache_size=config["cache_size"],
        use_aug=config["use_aug"], subset_per_class=config["train_per_class"],
        seed=config["seed"], strict_count=config["strict_count"],
    )
    val_loader = build_dataloader(
        config["data_root"], config["val_split"],
        batch_size=config["batch_size"], num_workers=config["num_workers"],
        input_size=config["input_size"], cache_size=config["cache_size"],
        subset_per_class=config["val_per_class"],
        seed=config["seed"], strict_count=config["strict_count"],
    )

    # ---- 模型 / 优化器 ----
    model = build_model(config["model_id"], num_classes=2)
    print(f"[run] {config['model_id']}: {count_params(model):,} parameters")
    optimizer = build_optimizer(
        config["optimizer"], config["lr"], config["weight_decay"],
        model.parameters(),
    )
    trainer = Trainer(model, optimizer, paddle.nn.CrossEntropyLoss(),
                      device=config["device"])

    start_epoch = 0
    if args.resume:
        start_epoch, _ = load_checkpoint(model, optimizer, args.resume)
        print(f"[run] resumed from {args.resume} at epoch {start_epoch}")

    # ---- 训练 ----
    t0 = time.time()
    history, best = trainer.fit(
        train_loader, val_loader,
        epochs=config["epochs"],
        out_dir=run_dir,
        ckpt_path=os.path.join(weights_dir, "best.pdparams"),
        log_prefix=f"[{config['model_id']}]",
        log_every=20,
        seed=config["seed"],
    )
    save_checkpoint(
        model, optimizer, config["epochs"],
        {"train_loss": history[-1]["train_loss"], "train_acc": history[-1]["train_acc"]},
        os.path.join(weights_dir, "last.pdparams"),
    )

    # ---- 统一评估（val_select，固定 0.5 阈值；校准由 F 角色用 val_calib 做）----
    best_path = os.path.join(weights_dir, "best.pdparams")
    if os.path.isfile(best_path) and best["epoch"] > 0:
        load_checkpoint(model, None, best_path)
        print(f"[run] loaded best checkpoint (epoch={best['epoch']})")

    y_true, y_prob, val_loss = trainer.predict(val_loader, trainer.loss_fn)
    metrics = binary_metrics(y_true, y_prob, threshold=config["threshold"])
    print(f"\n[eval on {config['val_split']}]")
    print(format_metrics(metrics))

    extra = {
        "model_id": config["model_id"],
        "params": count_params(model),
        "epochs": config["epochs"],
        "train_per_class": config["train_per_class"],
        "val_per_class": config["val_per_class"],
        "use_aug": config["use_aug"],
        "input_size": config["input_size"],
        "batch_size": config["batch_size"],
        "lr": config["lr"],
        "optimizer": config["optimizer"],
        "seed": config["seed"],
        "val_split": config["val_split"],
        "val_loss": val_loss,
        "best_epoch": best["epoch"],
        "train_seconds": round(time.time() - t0, 1),
        "device": config["device"],
        "paddle_version": paddle.__version__,
    }
    save_report(run_dir, metrics, y_true=y_true, y_prob=y_prob, extra=extra)
    print(f"\n[run] ALL DELIVERABLES IN {os.path.abspath(run_dir)}")


if __name__ == "__main__":
    main()
