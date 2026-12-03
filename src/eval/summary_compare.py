# -*- coding: utf-8 -*-
"""汇总对比各实验 (experiments/*/result/metrics_summary.json)。

输出到 artifacts/summary/:
  - summary_table.csv        指标汇总表
  - summary_table.md         三线表(Markdown)
  - bar_metrics.png          Accuracy/F1/AUC/MCC 对比柱状图
  - bar_params_time.png      参数量 & 训练时长对比
  - confusion_side_by_side.png  两模型混淆矩阵并排对比

用法:
  python src/eval/summary_compare.py
"""
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXP_DIR = os.path.join(ROOT, "experiments")
OUT_DIR = os.path.join(ROOT, "artifacts", "summary")

MODEL_LABEL = {
    "F01": "F01 VGG16",
    "F01_VGG11": "F01 VGG11",
    "F02": "F02 ResNet18",
    "F03": "F03 调参",
    "F04": "F04 增强A",
    "F05": "F05 增强B",
}

KEY_METRICS = [
    ("accuracy", "Accuracy"),
    ("macro_f1", "Macro-F1"),
    ("auc", "AUC"),
    ("mcc", "MCC"),
    ("precision", "Precision"),
    ("recall", "Recall"),
    ("specificity", "Specificity"),
    ("balanced_accuracy", "Balanced Acc"),
    ("youden_j", "Youden J"),
    ("val_loss", "Val Loss"),
]
EXTRA = [("params", "Params"), ("best_epoch", "Best Epoch"),
         ("train_seconds", "Train Time(s)")]


def collect_runs():
    runs = {}
    if not os.path.isdir(EXP_DIR):
        return runs
    for name in sorted(os.listdir(EXP_DIR)):
        path = os.path.join(EXP_DIR, name, "result", "metrics_summary.json")
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                runs[name] = json.load(f)
    return runs


def label_of(run_id):
    return MODEL_LABEL.get(run_id, run_id)


def fmt(v, digits=4):
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def write_tables(runs):
    os.makedirs(OUT_DIR, exist_ok=True)
    ids = list(runs.keys())
    header = ["Run"] + [n for _, n in KEY_METRICS] + \
             [n for _, n in EXTRA if n == "Params" or True]

    # csv
    with open(os.path.join(OUT_DIR, "summary_table.csv"), "w",
              newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        for rid in ids:
            m = runs[rid]
            row = [label_of(rid)]
            row += [fmt(m.get(k, "")) for k, _ in KEY_METRICS]
            row += [fmt(m.get(k, "")) for k, _ in EXTRA]
            w.writerow(row)

    # markdown 三线表
    lines = []
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for rid in ids:
        m = runs[rid]
        row = [label_of(rid)]
        row += [fmt(m.get(k, "")) for k, _ in KEY_METRICS]
        row += [fmt(m.get(k, "")) for k, _ in EXTRA]
        lines.append("| " + " | ".join(row) + " |")
    with open(os.path.join(OUT_DIR, "summary_table.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return lines


def plot_metrics(runs):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skip plots")
        return
    try:
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
    except Exception:
        pass

    ids = list(runs.keys())
    labels = [label_of(r) for r in ids]
    show = [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"),
            ("auc", "AUC"), ("mcc", "MCC")]
    width = 0.8 / len(show)
    x = range(len(ids))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, (key, name) in enumerate(show):
        vals = [runs[r].get(key, 0) for r in ids]
        bars = ax.bar([xi + i * width for xi in x], vals, width,
                      label=name)
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks([xi + (len(show) - 1) * width / 2 for xi in x])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("关键指标对比 (val_select, n=1600)")
    ax.legend(ncol=len(show), loc="upper center", fontsize=9,
              bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "bar_metrics.png"), dpi=160)
    plt.close(fig)

    # params & train time
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    params = [runs[r].get("params", 0) / 1e6 for r in ids]
    bars = axes[0].bar(labels, params, color="#4C72B0")
    axes[0].bar_label(bars, fmt="%.1fM", fontsize=9)
    axes[0].set_title("参数量 (M)")
    axes[0].tick_params(axis="x", labelsize=9)

    times = [runs[r].get("train_seconds", 0) / 3600 for r in ids]
    bars = axes[1].bar(labels, times, color="#DD8452")
    axes[1].bar_label(bars, fmt="%.1fh", fontsize=9)
    axes[1].set_title("训练时长 (h)")
    axes[1].tick_params(axis="x", labelsize=9)

    fig.suptitle("模型规模与训练成本对比")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "bar_params_time.png"), dpi=160)
    plt.close(fig)


def plot_confusion(runs):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    try:
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
    except Exception:
        pass

    n = len(runs)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, rid in zip(axes, runs):
        cm = runs[rid].get("confusion_matrix", {})
        tn, fp = cm.get("tn", 0), cm.get("fp", 0)
        fn, tp = cm.get("fn", 0), cm.get("tp", 0)
        # 行=真实(REAL,FAKE), 列=预测(REAL,FAKE)
        data = [[tn, fp], [fn, tp]]
        ax.imshow(data, cmap="Blues", vmin=0)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(data[i][j]), ha="center", va="center",
                        fontsize=13,
                        color="white" if data[i][j] > max(max(r) for r in data) / 2
                        else "black")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["pred REAL", "pred FAKE"], fontsize=9)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["true REAL", "true FAKE"], fontsize=9)
        acc = runs[rid].get("accuracy", 0)
        ax.set_title(f"{label_of(rid)}\nAcc={acc:.4f}", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "confusion_side_by_side.png"), dpi=160)
    plt.close(fig)


def main():
    runs = collect_runs()
    if not runs:
        print("未找到任何 metrics_summary.json (experiments/*/result/)")
        sys.exit(1)
    lines = write_tables(runs)
    plot_metrics(runs)
    plot_confusion(runs)
    print(f"汇总了 {len(runs)} 个实验: {', '.join(runs.keys())}")
    for ln in lines:
        print(ln)
    print(f"输出目录: {OUT_DIR}")


if __name__ == "__main__":
    main()
