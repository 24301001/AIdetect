"""Train one D-line run (M00-M11 or F03) with PaddlePaddle."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

from .common import (
    ARTIFACTS_DIR,
    EXPERIMENTS_DIR,
    device_name,
    ensure_dirs,
    load_manifest,
    paddle_version,
    parameter_count,
    read_yaml,
    save_predictions,
    set_seed,
    stratified_subset,
    write_json,
    write_yaml,
    compute_metrics,
    model_size_mb,
)
from .data import build_or_load_cache, make_loader, make_preview_loader
from .model import build_model

import numpy as np
import paddle


def _optimizer(model: paddle.nn.Layer, cfg: dict[str, Any], steps_per_epoch: int):
    name = str(cfg.get("optimizer", "AdamW")).lower()
    lr = float(cfg["lr"])
    wd = float(cfg.get("weight_decay", 0.0))
    scheduler_name = str(cfg.get("scheduler", "constant")).lower()

    if scheduler_name == "cosine":
        lr_scheduler = paddle.optimizer.lr.CosineAnnealingDecay(
            learning_rate=lr,
            T_max=max(1, int(cfg["epochs"])),
        )
    else:
        lr_scheduler = lr

    kwargs = dict(parameters=model.parameters(), learning_rate=lr_scheduler)
    if name == "adamw":
        opt = paddle.optimizer.AdamW(weight_decay=wd, **kwargs)
    elif name == "adam":
        opt = paddle.optimizer.Adam(weight_decay=wd, **kwargs)
    elif name == "sgd":
        # Paddle 3.3's SGD has no momentum argument; Momentum is the
        # equivalent "SGD + momentum" optimizer used by M04.
        opt = paddle.optimizer.Momentum(momentum=0.9, weight_decay=wd, **kwargs)
    else:
        raise ValueError(f"Unsupported optimizer: {name}")
    return opt, lr_scheduler


def _evaluate(model: paddle.nn.Layer, loader: paddle.io.DataLoader) -> tuple[dict, np.ndarray, np.ndarray]:
    model.eval()
    ys: list[np.ndarray] = []
    probs: list[np.ndarray] = []
    losses: list[float] = []
    loss_fn = paddle.nn.CrossEntropyLoss()
    with paddle.no_grad():
        for x, y in loader:
            logits = model(x)
            loss = loss_fn(logits, y)
            prob = paddle.nn.functional.softmax(logits, axis=1).numpy()
            ys.append(y.numpy().astype(np.int64))
            probs.append(prob.astype(np.float32))
            losses.append(float(loss))
    y_true = np.concatenate(ys, axis=0)
    y_prob = np.concatenate(probs, axis=0)
    metrics = compute_metrics(y_true, y_prob)
    metrics["loss"] = float(np.mean(losses)) if losses else float("nan")
    return metrics, y_true, y_prob


def run(config_path: str | Path) -> dict[str, Any]:
    ensure_dirs()
    cfg = read_yaml(config_path)
    run_id = str(cfg["run_id"])
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    run_dir = EXPERIMENTS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    write_yaml(run_dir / "config.yaml", cfg)

    print(f"=== {run_id} ===", flush=True)
    print(json.dumps(cfg, ensure_ascii=False, indent=2), flush=True)
    t_start = time.time()

    train_rows = stratified_subset(
        load_manifest("train"),
        per_class=int(cfg["train_per_class"]),
        seed=seed,
    )
    val_rows = stratified_subset(
        load_manifest("val_select"),
        per_class=int(cfg["val_per_class"]),
        seed=seed + 1,
    )
    input_size = int(cfg.get("input_size", 160))
    cache_size = int(cfg.get("cache_size", 176))

    print(f"train images={len(train_rows)} val images={len(val_rows)}", flush=True)
    x_train, y_train = build_or_load_cache(train_rows, "train", int(cfg["train_per_class"]), cache_size, seed)
    x_val, y_val = build_or_load_cache(val_rows, "val_select", int(cfg["val_per_class"]), cache_size, seed + 1)
    print(f"cache shapes: train={x_train.shape} val={x_val.shape}", flush=True)

    train_loader = make_loader(
        x_train,
        y_train,
        train=True,
        batch_size=int(cfg["batch_size"]),
        input_size=input_size,
        augmentation=str(cfg.get("augmentation", "basic")),
        seed=seed,
    )
    val_loader = make_loader(
        x_val,
        y_val,
        train=False,
        batch_size=int(cfg.get("eval_batch_size", 128)),
        input_size=input_size,
        augmentation="none",
        seed=seed + 1,
    )

    model = build_model(num_classes=2, pretrained=bool(cfg.get("pretrained", True)))
    params = parameter_count(model)
    size_mb = model_size_mb(model)
    print(f"params={params:,} fp32_size={size_mb:.2f} MB device={device_name()}", flush=True)

    opt, lr_scheduler = _optimizer(model, cfg, len(train_loader))
    loss_fn = paddle.nn.CrossEntropyLoss(label_smoothing=float(cfg.get("label_smoothing", 0.0)))

    best_f1 = -1.0
    best_acc = -1.0
    best_epoch = -1
    best_path = run_dir / "best.pdparams"
    history_path = run_dir / "history.csv"
    history_fields = [
        "epoch",
        "lr",
        "train_loss",
        "train_acc",
        "val_loss",
        "val_acc",
        "val_precision",
        "val_recall",
        "val_f1",
        "val_auc",
        "elapsed_sec",
    ]
    with history_path.open("w", encoding="utf-8", newline="") as f:
        csv.DictWriter(f, fieldnames=history_fields).writeheader()

    for epoch in range(1, int(cfg["epochs"]) + 1):
        model.train()
        epoch_loss = 0.0
        epoch_correct = 0
        epoch_n = 0
        t_epoch = time.time()
        for step, (x, y) in enumerate(train_loader, start=1):
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            opt.clear_grad()
            epoch_loss += float(loss) * int(y.shape[0])
            epoch_correct += int((logits.argmax(axis=1) == y).sum())
            epoch_n += int(y.shape[0])
            if step % 20 == 0:
                print(
                    f"  epoch {epoch} step {step}/{len(train_loader)} loss={float(loss):.4f}",
                    flush=True,
                )
        train_loss = epoch_loss / max(1, epoch_n)
        train_acc = epoch_correct / max(1, epoch_n)
        val_metrics, _, _ = _evaluate(model, val_loader)
        current_lr = float(opt.get_lr())
        row = {
            "epoch": epoch,
            "lr": f"{current_lr:.8g}",
            "train_loss": f"{train_loss:.6f}",
            "train_acc": f"{train_acc:.6f}",
            "val_loss": f"{val_metrics['loss']:.6f}",
            "val_acc": f"{val_metrics['accuracy']:.6f}",
            "val_precision": f"{val_metrics['precision']:.6f}",
            "val_recall": f"{val_metrics['recall']:.6f}",
            "val_f1": f"{val_metrics['f1']:.6f}",
            "val_auc": f"{val_metrics['auc']:.6f}",
            "elapsed_sec": f"{time.time() - t_epoch:.1f}",
        }
        with history_path.open("a", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, fieldnames=history_fields).writerow(row)
        print(
            f"epoch {epoch}: train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} val_f1={val_metrics['f1']:.4f} "
            f"val_auc={val_metrics['auc']:.4f} time={row['elapsed_sec']}s",
            flush=True,
        )

        if (val_metrics["f1"], val_metrics["accuracy"]) > (best_f1, best_acc):
            best_f1 = float(val_metrics["f1"])
            best_acc = float(val_metrics["accuracy"])
            best_epoch = epoch
            paddle.save(model.state_dict(), str(best_path))
            print(f"  saved best checkpoint at epoch {epoch}", flush=True)

        if str(cfg.get("scheduler", "constant")).lower() == "cosine":
            lr_scheduler.step()

    if not best_path.exists():
        raise RuntimeError("No best checkpoint was saved")

    # Re-evaluate the selected checkpoint and persist predictions for figures.
    model.set_state_dict(paddle.load(str(best_path)))
    best_metrics, y_true, y_prob = _evaluate(model, val_loader)
    save_predictions(run_dir / "val_predictions.csv", val_rows, y_true, y_prob)

    summary = {
        "run_id": run_id,
        "config": cfg,
        "framework": "PaddlePaddle",
        "paddle_version": paddle_version(),
        "device": device_name(),
        "parameters": params,
        "parameter_size_mb_fp32": round(size_mb, 3),
        "best_epoch": best_epoch,
        "best_val": best_metrics,
        "train_seconds": round(time.time() - t_start, 2),
        "checkpoint": str(best_path),
        "history": str(history_path),
        "predictions": str(run_dir / "val_predictions.csv"),
        "note": "CPU reduced-budget run; input_size=160, fixed balanced subset.",
    }
    write_json(run_dir / "summary.json", summary)
    write_json(ARTIFACTS_DIR / f"{run_id}_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
