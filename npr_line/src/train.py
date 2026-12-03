"""Single-run PaddlePaddle GPU training script for TinyJudge NPR experiments.

Strictly enforces:
  - Independent initialization per run (never resumes from another HPO run).
  - Model selection & Early Stopping strictly on `val_select`.
  - Complete reproducible logging: config.yaml, history.csv, summary.json,
    val_predictions.csv, and best.pdparams.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Any

import numpy as np
import paddle
import paddle.nn as nn

from .common import (
    PROJECT_ROOT,
    compute_metrics,
    config_hash,
    model_size_mb,
    parameter_count,
    read_yaml,
    save_predictions_csv,
    set_seed,
    setup_device,
    write_json,
    write_yaml,
)
from .data import (
    load_cifake_224_rows,
    load_cifake_raw32_rows,
    make_loader,
    sample_balanced_rows,
)
from .models import build_model, describe_architecture


def build_optimizer(
    model: nn.Layer,
    cfg: dict[str, Any],
    steps_per_epoch: int,
) -> tuple[paddle.optimizer.Optimizer, Any]:
    opt_name = str(cfg.get("optimizer", "AdamW")).lower()
    lr_val = float(cfg.get("lr", 2e-4))
    wd = float(cfg.get("weight_decay", 1e-4))
    sched_name = str(cfg.get("scheduler", "cosine")).lower()
    epochs = int(cfg.get("epochs", 6))
    total_steps = max(1, steps_per_epoch * epochs)

    if sched_name == "cosine":
        lr_sched: Any = paddle.optimizer.lr.CosineAnnealingDecay(
            learning_rate=lr_val,
            T_max=total_steps,
            eta_min=lr_val * 0.01,
        )
    elif sched_name == "constant":
        lr_sched = lr_val
    else:
        raise ValueError(f"Unsupported scheduler: {sched_name}")

    params = [p for p in model.parameters() if not p.stop_gradient]
    if opt_name == "adamw":
        opt = paddle.optimizer.AdamW(
            learning_rate=lr_sched,
            parameters=params,
            weight_decay=wd,
        )
    elif opt_name == "adam":
        opt = paddle.optimizer.Adam(
            learning_rate=lr_sched,
            parameters=params,
            weight_decay=wd,
        )
    elif opt_name == "sgd":
        opt = paddle.optimizer.Momentum(
            learning_rate=lr_sched,
            momentum=float(cfg.get("momentum", 0.9)),
            parameters=params,
            weight_decay=wd,
        )
    else:
        raise ValueError(f"Unsupported optimizer: {opt_name}")
    return opt, lr_sched


@paddle.no_grad()
def evaluate_loader(
    model: nn.Layer,
    loader: paddle.io.DataLoader,
    use_amp: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    all_logits = []
    all_labels = []
    total_loss = 0.0
    total_n = 0
    criterion = nn.CrossEntropyLoss()

    for x, y in loader:
        with paddle.amp.auto_cast(enable=use_amp, level="O1"):
            logits = model(x)
            loss = criterion(logits, y)
        bs = int(y.shape[0])
        total_loss += float(loss.item()) * bs
        total_n += bs
        all_logits.append(logits.astype("float32").numpy())
        all_labels.append(y.numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    avg_loss = total_loss / max(1, total_n)
    return labels_np, logits_np, avg_loss


def train_one_run(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = setup_device(prefer_gpu=bool(cfg.get("use_gpu", True)))
    use_amp = bool(cfg.get("use_amp", True)) and device.startswith("gpu")

    dataset_mode = str(cfg.get("dataset", "cifake_224"))
    input_size = int(cfg.get("input_size", 224))
    train_per_class = cfg.get("train_per_class", None)
    val_per_class = cfg.get("val_per_class", None)
    batch_size = int(cfg.get("batch_size", 64))
    eval_batch_size = int(cfg.get("eval_batch_size", 128))
    num_workers = int(cfg.get("num_workers", 4))
    epochs = int(cfg.get("epochs", 6))
    patience = int(cfg.get("patience", 5))
    augmentation = str(cfg.get("augmentation", "basic"))
    aug_prob = float(cfg.get("aug_prob", 0.3))
    label_smoothing = float(cfg.get("label_smoothing", 0.0))
    use_class_weight = bool(cfg.get("class_weight", True))

    if dataset_mode == "cifake_224":
        train_rows = load_cifake_224_rows("train")
        val_rows = load_cifake_224_rows("val_select")
        cache_ram = False
    elif dataset_mode == "cifake_raw32":
        train_rows = load_cifake_raw32_rows("train")
        val_rows = load_cifake_raw32_rows("val_select")
        cache_ram = True
    else:
        raise ValueError(f"Unsupported dataset mode: {dataset_mode}")

    train_rows = sample_balanced_rows(train_rows, train_per_class, seed=seed)
    val_rows = sample_balanced_rows(val_rows, val_per_class, seed=seed + 1)

    train_loader = make_loader(
        train_rows,
        train=True,
        batch_size=batch_size,
        input_size=input_size,
        augmentation=augmentation,
        aug_prob=aug_prob,
        seed=seed,
        num_workers=num_workers,
        cache_in_ram=cache_ram,
    )
    val_loader = make_loader(
        val_rows,
        train=False,
        batch_size=eval_batch_size,
        input_size=input_size,
        augmentation="none",
        seed=seed,
        num_workers=num_workers,
        cache_in_ram=cache_ram,
    )

    model = build_model(
        arch=str(cfg.get("arch", "npr_resnet50")),
        num_classes=2,
        pretrained=bool(cfg.get("pretrained", True)),
        npr_mode=str(cfg.get("npr_mode", "nearest")),
        stem_mode=str(cfg.get("stem_mode", "standard")),
        dropout=float(cfg.get("dropout", 0.0)),
    )
    arch_info = describe_architecture(model)

    # Optional inverse-frequency class weighting for slight 40,000 : 38,961 imbalance
    weight_tensor = None
    if use_class_weight:
        n_real = sum(1 for r in train_rows if int(r["label"]) == 0)
        n_fake = sum(1 for r in train_rows if int(r["label"]) == 1)
        total = n_real + n_fake
        w0 = total / (2.0 * max(1, n_real))
        w1 = total / (2.0 * max(1, n_fake))
        weight_tensor = paddle.to_tensor([w0, w1], dtype="float32")

    steps_per_epoch = len(train_loader)
    optimizer, lr_sched = build_optimizer(model, cfg, steps_per_epoch)
    scaler = paddle.amp.GradScaler(init_loss_scaling=1024.0) if use_amp else None

    write_yaml(out_dir / "config.yaml", cfg)

    history: list[dict[str, Any]] = []
    best_score = -1.0
    best_epoch = 0
    best_val_metrics: dict[str, Any] = {}
    best_val_logits: np.ndarray | None = None
    best_val_labels: np.ndarray | None = None
    no_improve = 0

    t_start = time.perf_counter()
    print(
        f"\n=== [{cfg['run_id']}] arch={cfg.get('arch')} dataset={dataset_mode} "
        f"train={len(train_rows)} val={len(val_rows)} bs={batch_size} lr={cfg.get('lr')} "
        f"opt={cfg.get('optimizer')} aug={augmentation} device={device} amp={use_amp} ===",
        flush=True,
    )

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tr_loss_sum = 0.0
        tr_correct = 0
        tr_total = 0

        for x, y in train_loader:
            optimizer.clear_grad()
            with paddle.amp.auto_cast(enable=use_amp, level="O1"):
                logits = model(x)
                if label_smoothing > 0.0:
                    y_oh = paddle.nn.functional.one_hot(y, num_classes=2)
                    y_smooth = y_oh * (1.0 - label_smoothing) + 0.5 * label_smoothing
                    log_p = paddle.nn.functional.log_softmax(logits, axis=-1)
                    if weight_tensor is not None:
                        sample_w = paddle.gather(weight_tensor, y)
                        loss = -paddle.sum(y_smooth * log_p, axis=-1) * sample_w
                        loss = paddle.mean(loss)
                    else:
                        loss = paddle.mean(-paddle.sum(y_smooth * log_p, axis=-1))
                else:
                    loss = paddle.nn.functional.cross_entropy(
                        logits, y, weight=weight_tensor
                    )

            if scaler is not None:
                scaled = scaler.scale(loss)
                scaled.backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            if isinstance(lr_sched, paddle.optimizer.lr.LRScheduler):
                lr_sched.step()

            bs = int(y.shape[0])
            tr_loss_sum += float(loss.item()) * bs
            preds = paddle.argmax(logits, axis=1)
            tr_correct += int((preds == y).astype("int64").sum().item())
            tr_total += bs

        tr_loss = tr_loss_sum / max(1, tr_total)
        tr_acc = tr_correct / max(1, tr_total)

        val_y, val_logits, val_loss = evaluate_loader(model, val_loader, use_amp=use_amp)
        val_m = compute_metrics(val_y, val_logits)
        val_m["loss"] = float(val_loss)
        ep_sec = time.perf_counter() - ep_t0

        cur_lr = (
            float(lr_sched.get_lr())
            if isinstance(lr_sched, paddle.optimizer.lr.LRScheduler)
            else float(lr_sched)
        )
        ep_row = {
            "epoch": epoch,
            "lr": cur_lr,
            "train_loss": tr_loss,
            "train_acc": tr_acc,
            "val_loss": val_loss,
            "val_acc": val_m["accuracy"],
            "val_precision": val_m["precision"],
            "val_recall": val_m["recall"],
            "val_f1": val_m["f1"],
            "val_macro_f1": val_m["macro_f1"],
            "val_auc": val_m["auc"],
            "val_ece": val_m["ece"],
            "epoch_seconds": ep_sec,
        }
        history.append(ep_row)
        print(
            f"  Epoch {epoch:02d}/{epochs:02d} ({ep_sec:.1f}s) | "
            f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_m['accuracy']:.4f} "
            f"val_macro_f1={val_m['macro_f1']:.4f} val_auc={val_m['auc']:.4f}",
            flush=True,
        )

        # Select best checkpoint strictly by val_select Macro-F1 (tie-break by AUC)
        score = val_m["macro_f1"] + 1e-4 * (val_m["auc"] if np.isfinite(val_m["auc"]) else 0.0)
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_val_metrics = dict(val_m)
            best_val_logits = val_logits
            best_val_labels = val_y
            no_improve = 0
            paddle.save(model.state_dict(), str(out_dir / "best.pdparams"))
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping at epoch {epoch} (patience={patience})", flush=True)
                break

    total_seconds = time.perf_counter() - t_start

    # Save history.csv
    hist_path = out_dir / "history.csv"
    with hist_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    # Save best val_predictions.csv
    assert best_val_labels is not None and best_val_logits is not None
    save_predictions_csv(
        out_dir / "val_predictions.csv", val_rows, best_val_labels, best_val_logits
    )

    summary = {
        "run_id": cfg["run_id"],
        "variable": cfg.get("variable", ""),
        "config_hash": config_hash(cfg),
        "config": cfg,
        "architecture": arch_info,
        "framework": "PaddlePaddle",
        "paddle_version": str(paddle.__version__),
        "device": device,
        "use_amp": use_amp,
        "n_train": len(train_rows),
        "n_val_select": len(val_rows),
        "parameters": parameter_count(model),
        "model_size_mb_fp32": round(model_size_mb(model), 4),
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "best_val_select": best_val_metrics,
        "train_seconds": round(total_seconds, 2),
        "checkpoint": str(out_dir / "best.pdparams"),
    }
    write_json(out_dir / "summary.json", summary)
    print(
        f"==> [{cfg['run_id']}] DONE in {total_seconds:.1f}s | best_epoch={best_epoch} "
        f"val_acc={best_val_metrics['accuracy']:.4f} val_macro_f1={best_val_metrics['macro_f1']:.4f} "
        f"val_auc={best_val_metrics['auc']:.4f}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a single NPR experiment run.")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Optional output directory (defaults to npr_line/experiments/<run_id>).",
    )
    args = parser.parse_args()
    cfg = read_yaml(args.config)
    out_dir = Path(args.out_dir) if args.out_dir else (PROJECT_ROOT / "experiments" / cfg["run_id"])
    train_one_run(cfg, out_dir)


if __name__ == "__main__":
    main()
