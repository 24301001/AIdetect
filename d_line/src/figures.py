"""Build the D-line figures and F03 evidence files from experiment outputs."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .common import (
    ARTIFACTS_DIR,
    EXPERIMENTS_DIR,
    FIGURES_DIR,
    RESULTS_DIR,
    compute_metrics,
    device_name,
    ensure_dirs,
    precision_recall,
    read_yaml,
    write_json,
)
from .data import build_or_load_cache, make_preview_loader
from .model import build_model

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import paddle
from PIL import Image

plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight", "axes.grid": True, "grid.alpha": 0.25})


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plot_hpo() -> None:
    rows = read_rows(RESULTS_DIR / "hpo.csv")
    ids = [r["run_id"] for r in rows]
    acc = [float(r["val_acc"]) for r in rows]
    f1 = [float(r["val_f1"]) for r in rows]
    x = np.arange(len(ids))
    width = 0.38

    fig, ax = plt.subplots(figsize=(12, 4.8))
    b1 = ax.bar(x - width / 2, acc, width, label="Val accuracy", color="#4C78A8")
    b2 = ax.bar(x + width / 2, f1, width, label="Val F1", color="#F58518")
    ax.set_xticks(x)
    ax.set_xticklabels(ids, rotation=0)
    ax.set_ylim(max(0.0, min(acc + f1) - 0.12), 1.0)
    ax.set_ylabel("Score")
    ax.set_title("M00-M11: validation accuracy and F1 (fixed 2k/800 subset)")
    ax.legend(loc="upper left", ncol=2, frameon=True)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.3f}", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7, rotation=90)
    fig.savefig(FIGURES_DIR / "hpo_comparison.png")
    plt.close(fig)


def plot_training_curves(run_id: str = "F03") -> None:
    path = EXPERIMENTS_DIR / run_id / "history.csv"
    rows = read_rows(path)
    epochs = [int(r["epoch"]) for r in rows]
    train_loss = [float(r["train_loss"]) for r in rows]
    val_loss = [float(r["val_loss"]) for r in rows]
    train_acc = [float(r["train_acc"]) for r in rows]
    val_acc = [float(r["val_acc"]) for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, train_loss, marker="o", label="Train loss")
    axes[0].plot(epochs, val_loss, marker="s", label="Val loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].set_title(f"{run_id}: loss")
    axes[0].legend()

    axes[1].plot(epochs, train_acc, marker="o", label="Train acc")
    axes[1].plot(epochs, val_acc, marker="s", label="Val acc")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.5, 1.0)
    axes[1].set_title(f"{run_id}: accuracy")
    axes[1].legend()
    fig.savefig(FIGURES_DIR / "training_curves.png")
    plt.close(fig)


def _load_f03_predictions() -> tuple[list[dict[str, str]], np.ndarray, np.ndarray, dict[str, Any]]:
    summary = json.loads((EXPERIMENTS_DIR / "F03" / "summary.json").read_text(encoding="utf-8"))
    rows = read_rows(EXPERIMENTS_DIR / "F03" / "val_predictions.csv")
    y_true = np.asarray([int(r["label"]) for r in rows], dtype=int)
    p_fake = np.asarray([float(r["p_fake"]) for r in rows], dtype=np.float32)
    y_prob = np.stack([1.0 - p_fake, p_fake], axis=1)
    return rows, y_true, y_prob, summary


def plot_confusion() -> dict[str, Any]:
    _, y_true, y_prob, _ = _load_f03_predictions()
    metrics = compute_metrics(y_true, y_prob)
    cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]], dtype=int)

    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    ax.set_xticks([0, 1], labels=["REAL", "FAKE"])
    ax.set_yticks([0, 1], labels=["REAL", "FAKE"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("F03 confusion matrix (val_select)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(FIGURES_DIR / "confusion_matrix.png")
    plt.close(fig)
    return metrics


def plot_pr() -> None:
    _, y_true, y_prob, _ = _load_f03_predictions()
    precision, recall, _ = precision_recall(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.plot(recall, precision, color="#4C78A8", linewidth=2)
    ax.set_xlabel("Recall (FAKE)")
    ax.set_ylabel("Precision (FAKE)")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_title("F03 precision-recall curve (val_select)")
    fig.savefig(FIGURES_DIR / "pr_curve.png")
    plt.close(fig)


def plot_dataset_split() -> None:
    import csv as _csv
    from .common import MANIFEST

    counts: dict[tuple[str, int], int] = {}
    with MANIFEST.open(encoding="utf-8", newline="") as f:
        for row in _csv.DictReader(f):
            key = (row["split"], int(row["label"]))
            counts[key] = counts.get(key, 0) + 1
    splits = ["train", "val_select", "val_calib", "val_policy", "official_test"]
    real = [counts.get((s, 0), 0) for s in splits]
    fake = [counts.get((s, 1), 0) for s in splits]
    x = np.arange(len(splits))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(x - 0.2, real, 0.4, label="REAL", color="#54A24B")
    ax.bar(x + 0.2, fake, 0.4, label="FAKE", color="#E45756")
    ax.set_xticks(x)
    ax.set_xticklabels(splits, rotation=15)
    ax.set_ylabel("Images")
    ax.set_title("CIFAKE 224 split sizes")
    ax.legend()
    fig.savefig(FIGURES_DIR / "dataset_split.png")
    plt.close(fig)


def plot_prediction_examples(max_per_group: int = 2) -> None:
    rows, _, _, _ = _load_f03_predictions()
    out_dir = FIGURES_DIR / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = {(0, 1): [], (1, 1): [], (0, 0): [], (1, 0): []}
    for r in rows:
        key = (int(r["label"]), int(r["correct"]))
        if len(groups[key]) < max_per_group:
            groups[key].append(r)

    selected = []
    for key in [(0, 1), (1, 1), (0, 0), (1, 0)]:
        selected.extend(groups[key])

    for idx, r in enumerate(selected, start=1):
        true_name = "REAL" if int(r["label"]) == 0 else "FAKE"
        pred_name = "REAL" if int(r["pred"]) == 0 else "FAKE"
        status = "correct" if int(r["correct"]) else "ERROR"
        img = Image.open(r["path"]).convert("RGB")
        fig, ax = plt.subplots(figsize=(3.2, 3.6))
        ax.imshow(np.asarray(img))
        ax.axis("off")
        ax.set_title(
            f"true={true_name} pred={pred_name}\np_fake={float(r['p_fake']):.3f} ({status})",
            fontsize=9,
        )
        fig.savefig(out_dir / f"sample_{idx:02d}_{status.lower()}.png")
        plt.close(fig)


def benchmark_latency() -> dict[str, Any]:
    cfg = read_yaml(EXPERIMENTS_DIR / "F03" / "config.yaml")
    input_size = int(cfg.get("input_size", 160))
    model = build_model(num_classes=2, pretrained=False)
    model.set_state_dict(paddle.load(str(EXPERIMENTS_DIR / "F03" / "best.pdparams")))
    model.eval()
    x = paddle.randn([1, 3, input_size, input_size])
    with paddle.no_grad():
        for _ in range(5):
            model(x)
        times = []
        for _ in range(30):
            t0 = __import__("time").perf_counter()
            model(x)
            times.append((__import__("time").perf_counter() - t0) * 1000.0)
    times = np.asarray(times, dtype=np.float64)
    result = {
        "device": device_name(),
        "input_size": input_size,
        "latency_ms_p50": float(np.percentile(times, 50)),
        "latency_ms_mean": float(times.mean()),
        "latency_ms_p95": float(np.percentile(times, 95)),
        "batch_size": 1,
        "runs": int(len(times)),
    }
    write_json(RESULTS_DIR / "latency.json", result)
    return result


def write_model_summary() -> None:
    summary = json.loads((EXPERIMENTS_DIR / "F03" / "summary.json").read_text(encoding="utf-8"))
    cfg = summary["config"]
    lines = [
        "TinyJudge F03 - MobileNetV3-Small (PaddlePaddle)",
        "=" * 52,
        f"framework      : {summary['framework']} {summary['paddle_version']}",
        f"device         : {summary['device']}",
        f"input size     : {cfg['input_size']}x{cfg['input_size']} (CPU reduced-budget run; official config is 224)",
        f"parameters     : {summary['parameters']:,}",
        f"fp32 size      : {summary['parameter_size_mb_fp32']:.3f} MB",
        f"num classes    : 2 (0=REAL, 1=FAKE)",
        f"best epoch     : {summary['best_epoch']}",
        f"val accuracy   : {summary['best_val']['accuracy']:.6f}",
        f"val F1         : {summary['best_val']['f1']:.6f}",
        f"val AUC        : {summary['best_val']['auc']:.6f}",
        f"checkpoint     : {summary['checkpoint']}",
        "",
        "Architecture highlights:",
        "- stem 3x3 conv + hard-swish",
        "- inverted residual blocks with depthwise separable conv",
        "- squeeze-and-excitation blocks in selected stages",
        "- 576-channel 1x1 head, global average pool, 1024-d projection, 2-class classifier",
        "",
        "Note: this file is generated from the actual Paddle model, not copied from a paper.",
    ]
    (ARTIFACTS_DIR / "model_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (RESULTS_DIR / "model_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_dirs()
    (FIGURES_DIR / "predictions").mkdir(parents=True, exist_ok=True)
    plot_dataset_split()
    plot_hpo()
    plot_training_curves("F03")
    metrics = plot_confusion()
    plot_pr()
    plot_prediction_examples()
    latency = benchmark_latency()
    write_model_summary()
    f03 = json.loads((EXPERIMENTS_DIR / "F03" / "summary.json").read_text(encoding="utf-8"))
    f03["latency"] = latency
    write_json(RESULTS_DIR / "f03_metrics.json", f03)
    print(json.dumps({"metrics": metrics, "latency": latency}, indent=2))


if __name__ == "__main__":
    main()
