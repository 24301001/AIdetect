"""TinyJudge C 任务：统一评估入口。

evaluate_model: 跑一遍 DataLoader，收集 y_true / p_fake / loss
save_report:   result/metrics_summary.json + result/metrics_summary.csv
               + figures/*.png（混淆矩阵、ROC、PR、F1、P/R-confidence 曲线）
"""
import csv
import json
import os

import numpy as np
import paddle

from .metrics import (
    binary_metrics,
    roc_curve,
    pr_curve,
    f1_curve,
    average_precision,
    confidence_curves,
)


@paddle.no_grad()
def evaluate_model(model, dataloader, loss_fn=None):
    """返回 (y_true, y_prob, avg_loss)，y_prob 为 P(FAKE)。"""
    model.eval()
    y_true_all, y_prob_all = [], []
    total_loss, n_batches = 0.0, 0
    for images, labels in dataloader:
        logits = model(images)
        if loss_fn is not None:
            total_loss += float(loss_fn(logits, labels))
            n_batches += 1
        probs = paddle.nn.functional.softmax(logits, axis=1).numpy()
        y_true_all.append(labels.numpy())
        y_prob_all.append(probs[:, 1])
    y_true = np.concatenate(y_true_all)
    y_prob = np.concatenate(y_prob_all)
    avg_loss = total_loss / n_batches if n_batches else float("nan")
    return y_true, y_prob, avg_loss


def _plot_curves(y_true, y_prob, metrics, fig_dir):
    """生成混淆矩阵 / ROC / PR / F1 / P / R 曲线图。matplotlib 缺失时跳过。"""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skip curve plots")
        return []

    os.makedirs(fig_dir, exist_ok=True)
    saved = []

    # 混淆矩阵（对比 yolov5 confusion_matrix.png 的呈现形式）
    cm = metrics["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(4, 3.5))
    matrix = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["pred REAL", "pred FAKE"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["true REAL", "true FAKE"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{matrix[i][j]}", ha="center", va="center",
                    color="white" if matrix[i][j] > max(matrix[0][0], matrix[1][1]) / 2 else "black")
    fig.colorbar(im)
    ax.set_title(f"Confusion Matrix (AUC={metrics['auc']:.3f})")
    path = os.path.join(fig_dir, "confusion_matrix.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(path)

    # ROC 曲线
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.plot(fpr, tpr, label=f"ROC (AUC={metrics['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve (positive=FAKE)")
    ax.legend(loc="lower right")
    path = os.path.join(fig_dir, "ROC_curve.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(path)

    # PR 曲线：阈值取所有唯一分数，避免均匀网格在饱和置信度区产生虚假陡升
    prec, rec, _ = pr_curve(y_true, y_prob)
    ap = average_precision(y_true, y_prob)
    order = np.argsort(rec, kind="mergesort")
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.plot(rec[order], prec[order], label=f"PR (AP={ap:.3f})")
    ax.set_xlabel("Recall (FAKE)")
    ax.set_ylabel("Precision (FAKE)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title("PR Curve")
    ax.legend(loc="lower left")
    path = os.path.join(fig_dir, "PR_curve.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(path)

    # Precision-Confidence / Recall-Confidence（对标 yolov5 P_curve.png / R_curve.png）
    conf, p_conf, r_conf = confidence_curves(y_true, y_prob)
    for name, values, title, ylabel, at_t in (
        ("P_curve.png", p_conf, "Precision-Confidence Curve", "Precision (FAKE)",
         metrics["precision"]),
        ("R_curve.png", r_conf, "Recall-Confidence Curve", "Recall (FAKE)",
         metrics["recall"]),
    ):
        fig, ax = plt.subplots(figsize=(4, 3.5))
        ax.plot(conf, values, label=f"@{metrics['threshold']:.2f} = {at_t:.3f}")
        ax.set_xlabel("Confidence threshold on P(FAKE)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_title(title)
        ax.legend(loc="lower left")
        path = os.path.join(fig_dir, name)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved.append(path)

    # F1 vs threshold（帮助复核阈值选择）
    f1s, thresholds, best_t = f1_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.plot(thresholds, f1s, label=f"F1 (best@t={best_t:.3f})")
    ax.axvline(metrics["threshold"], color="r", ls="--", lw=0.8,
               label=f"used t={metrics['threshold']:.2f}")
    ax.set_xlabel("Threshold on P(FAKE)")
    ax.set_ylabel("F1")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title("F1 Curve")
    ax.legend(loc="lower center")
    path = os.path.join(fig_dir, "F1_curve.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(path)

    return saved


def _json_safe(obj):
    """递归转换 paddle.Tensor / numpy 类型，保证可 JSON 序列化。"""
    import paddle

    if isinstance(obj, paddle.Tensor):
        return obj.item() if obj.numel() == 1 else obj.numpy().tolist()
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def save_report(run_dir, metrics, y_true=None, y_prob=None, extra=None):
    """保存 result/metrics_summary.{json,csv} 与 figures/*.png。"""
    result_dir = os.path.join(run_dir, "result")
    fig_dir = os.path.join(run_dir, "figures")
    os.makedirs(result_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    record = {k: v for k, v in metrics.items() if k != "confusion_matrix"}
    record["confusion_matrix"] = metrics["confusion_matrix"]
    record["per_class"] = metrics["per_class"]
    if extra:
        record.update(extra)
    record = _json_safe(record)

    # JSON（完整）
    with open(os.path.join(result_dir, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)

    # CSV（单行，yolov5 results.csv 的呈现形式；多个 run 可追加合并）
    flat = {
        "threshold": metrics["threshold"],
        "n": metrics["n"],
        "accuracy": metrics["accuracy"],
        "error_rate": metrics["error_rate"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "specificity": metrics["specificity"],
        "f1": metrics["f1"],
        "macro_f1": metrics["macro_f1"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "gmeans": metrics["gmeans"],
        "mcc": metrics["mcc"],
        "auc": metrics["auc"],
        "youden_j": metrics["youden_j"],
        "tp": metrics["confusion_matrix"]["tp"],
        "fp": metrics["confusion_matrix"]["fp"],
        "tn": metrics["confusion_matrix"]["tn"],
        "fn": metrics["confusion_matrix"]["fn"],
    }
    if extra:
        for k, v in extra.items():
            v = _json_safe(v)
            if isinstance(v, (dict, list)):
                continue
            flat[k] = v
    csv_path = os.path.join(result_dir, "metrics_summary.csv")
    new_file = not os.path.isfile(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat))
        if new_file:
            writer.writeheader()
        writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in flat.items()})

    # 预测明细（便于后续不重训就能重画曲线）
    if y_true is not None and y_prob is not None:
        np.savez_compressed(os.path.join(result_dir, "predictions.npz"),
                            y_true=np.asarray(y_true), y_prob=np.asarray(y_prob))

    # 曲线图
    plots = []
    if y_true is not None and y_prob is not None:
        plots = _plot_curves(y_true, y_prob, metrics, fig_dir)

    print(f"[eval] report saved to {result_dir} + {fig_dir} "
          f"(json+csv, {len(plots)} curve plots)")
    return record
