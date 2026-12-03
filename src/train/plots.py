"""TinyJudge C 任务：训练过程曲线图（对标 yolov5 results.png 的呈现形式）。

输出落到 out_dir/figures/results.png；逐 epoch 表格数据在 out_dir/result/。
"""
import os


def _ema(values, alpha):
    """指数滑动平均，仅用于叠加趋势线，不改变原始逐 epoch 数值。"""
    out, prev = [], None
    for v in values:
        if v is None:
            out.append(None)
            continue
        prev = float(v) if prev is None else alpha * prev + (1 - alpha) * float(v)
        out.append(prev)
    return out


def plot_history(history, out_dir, smooth=0.0):
    """history: list of dict，含 epoch/train_loss/train_acc/val_loss/val_acc/val_f1。

    输出 figures/results.png：左列 loss，右列 acc/F1，train 与 val 同图对比。
    smooth>0 时叠加 EMA 虚线趋势线（如 0.6），用于区分趋势与逐 epoch 抖动。
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skip results.png")
        return None

    epochs = [h["epoch"] for h in history]

    def col(key):
        return [h.get(key) for h in history]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(epochs, col("train_loss"), marker="o", ms=3, label="train_loss")
    if any(v is not None for v in col("val_loss")):
        axes[0].plot(epochs, col("val_loss"), marker="o", ms=3, label="val_loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, col("train_acc"), marker="o", ms=3, label="train_acc")
    if any(v is not None for v in col("val_acc")):
        axes[1].plot(epochs, col("val_acc"), marker="o", ms=3, label="val_acc")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    if any(v is not None for v in col("val_f1")):
        axes[2].plot(epochs, col("val_f1"), marker="o", ms=3, label="val_f1")
        axes[2].set_xlabel("epoch")
        axes[2].set_ylabel("F1 (FAKE)")
        axes[2].set_title("Validation F1")
        axes[2].legend()
    axes[2].grid(alpha=0.3)

    if smooth > 0:
        for ax, keys in zip(axes, (("train_loss", "val_loss"),
                                  ("train_acc", "val_acc"),
                                  ("val_f1",))):
            for key in keys:
                vals = col(key)
                if any(v is not None for v in vals):
                    ax.plot(epochs, _ema(vals, smooth), ls="--", lw=1,
                            alpha=0.8, label="_nolegend_")

    fig.suptitle("Training Results")
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    path = os.path.join(fig_dir, "results.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[train] curves saved to {path}")
    return path
