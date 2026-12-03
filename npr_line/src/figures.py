"""Generate all evaluation, ablation, calibration, NPR residual visualization,
and error-case figures for TinyJudge NPR line.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import paddle
from PIL import Image

from .common import MEAN, PROJECT_ROOT, STD, pr_and_roc, read_json, softmax_np
from .npr_ops import SingleScaleNPR

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FIG_DIR = PROJECT_ROOT / "figures"
RES_DIR = PROJECT_ROOT / "results"
EXP_DIR = PROJECT_ROOT / "experiments"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plot_hpo_comparison() -> None:
    p = RES_DIR / "hpo_npr.csv"
    if not p.is_file():
        return
    rows = _read_csv(p)
    ids = [r["run_id"] for r in rows]
    accs = [float(r["val_acc"]) * 100 for r in rows]
    f1s = [float(r["val_macro_f1"]) * 100 for r in rows]
    aucs = [float(r["val_auc"]) * 100 for r in rows]

    x = np.arange(len(ids))
    w = 0.27
    fig, ax = plt.subplots(figsize=(13, 5.2), dpi=160)
    ax.bar(x - w, accs, w, label="Val Accuracy (%)", color="#4C78A8")
    ax.bar(x, f1s, w, label="Val Macro-F1 (%)", color="#F58518")
    ax.bar(x + w, aucs, w, label="Val ROC-AUC (%)", color="#54A24B")

    for i, val in enumerate(f1s):
        ax.text(x[i], val + 0.35, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(ids, fontsize=9)
    lo = max(50.0, min(accs + f1s) - 5.0)
    ax.set_ylim(lo, 101.5)
    ax.set_ylabel("Score (%)")
    ax.set_title("NPR Hyperparameter Tuning & Architecture Ablation (N00–N12 on Val-Select)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "hpo_comparison.png")
    plt.close(fig)


def plot_ablation_architecture() -> None:
    p = RES_DIR / "ablation_npr.csv"
    if not p.is_file():
        return
    rows = _read_csv(p)
    labels = [f"{r['run_id']}\n{r['arch']}\n({r['augmentation']})" for r in rows]
    f1s = [float(r["val_macro_f1"]) * 100 for r in rows]
    aucs = [float(r["val_auc"]) * 100 for r in rows]

    x = np.arange(len(rows))
    w = 0.34
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=160)
    ax.bar(x - w / 2, f1s, w, label="Val Macro-F1 (%)", color="#E45756")
    ax.bar(x + w / 2, aucs, w, label="Val AUC (%)", color="#4C78A8")
    for i, (f1v, aucv) in enumerate(zip(f1s, aucs)):
        ax.text(x[i] - w / 2, f1v + 0.25, f"{f1v:.2f}", ha="center", va="bottom", fontsize=8)
        ax.text(x[i] + w / 2, aucv + 0.25, f"{aucv:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    lo = max(60.0, min(f1s) - 4.0)
    ax.set_ylim(lo, 101.5)
    ax.set_ylabel("Score (%)")
    ax.set_title("Controlled Ablation: No-NPR vs Canonical NPR vs MS-NPR vs MS-NPR-ECA")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ablation_architecture.png")
    plt.close(fig)


def plot_training_curves() -> None:
    fids = ["F_NPR_Base", "F_NPR_Best", "F_NPR_Robust", "F_NPR_Raw32"]
    available = [fid for fid in fids if (EXP_DIR / fid / "history.csv").is_file()]
    if not available:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=160)
    colors = ["#4C78A8", "#E45756", "#54A24B", "#B279A2"]
    for fid, col in zip(available, colors):
        rows = _read_csv(EXP_DIR / fid / "history.csv")
        ep = [int(r["epoch"]) for r in rows]
        tr_loss = [float(r["train_loss"]) for r in rows]
        val_loss = [float(r["val_loss"]) for r in rows]
        val_acc = [float(r["val_acc"]) * 100 for r in rows]
        val_f1 = [float(r["val_macro_f1"]) * 100 for r in rows]

        axes[0].plot(ep, tr_loss, linestyle="--", alpha=0.6, color=col)
        axes[0].plot(ep, val_loss, marker="o", markersize=3.5, label=fid, color=col)
        axes[1].plot(ep, val_acc, marker="o", markersize=3.5, label=fid, color=col)
        axes[2].plot(ep, val_f1, marker="s", markersize=3.5, label=fid, color=col)

    axes[0].set_title("Loss (dashed=Train, solid=Val)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(alpha=0.35)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Val-Select Accuracy (%)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(alpha=0.35)
    axes[1].legend(fontsize=8)

    axes[2].set_title("Val-Select Macro-F1 (%)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Macro-F1 (%)")
    axes[2].grid(alpha=0.35)
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "training_curves.png")
    plt.close(fig)


def plot_confusion_and_curves() -> None:
    best_eval = RES_DIR / "eval_F_NPR_Best.json"
    if best_eval.is_file():
        rep = read_json(best_eval)
        tr = rep["official_test_raw"]
        cm = np.array([[tr["tn"], tr["fp"]], [tr["fn"], tr["tp"]]], dtype=np.int64)
        fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=160)
        im = ax.imshow(cm, cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred REAL", "Pred FAKE"])
        ax.set_yticklabels(["True REAL", "True FAKE"])
        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                pct = cm[i, j] / cm[i].sum() * 100.0
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:,}\n({pct:.2f}%)",
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=11,
                    fontweight="bold",
                )
        ax.set_title(
            f"F_NPR_Best Confusion Matrix (CIFAKE Official Test 20k)\n"
            f"Acc={tr['accuracy']*100:.2f}% | Macro-F1={tr['macro_f1']*100:.2f}% | AUC={tr['auc']*100:.2f}%"
        )
        fig.tight_layout()
        fig.savefig(FIG_DIR / "confusion_matrix.png")
        plt.close(fig)

    # ROC & PR curves across all 4 final models
    fids = ["F_NPR_Base", "F_NPR_Best", "F_NPR_Robust", "F_NPR_Raw32"]
    available = [fid for fid in fids if (EXP_DIR / fid / "official_test_logits.npz").is_file()]
    if available:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.8), dpi=160)
        for fid in available:
            data = np.load(EXP_DIR / fid / "official_test_logits.npz")
            y = data["y_true"]
            logits = data["logits"]
            T = float(data["temperature"][0])
            curves = pr_and_roc(y, logits / T)
            rep = read_json(RES_DIR / f"eval_{fid}.json")
            auc = rep["official_test_raw"]["auc"]
            ax1.plot(curves["fpr"], curves["tpr"], lw=1.8, label=f"{fid} (AUC={auc:.4f})")
            ax2.plot(curves["recall"], curves["precision"], lw=1.8, label=fid)

        ax1.plot([0, 1], [0, 1], "k--", alpha=0.35)
        ax1.set_title("ROC Curve (CIFAKE Official Test 20k)")
        ax1.set_xlabel("False Positive Rate")
        ax1.set_ylabel("True Positive Rate")
        ax1.grid(alpha=0.35)
        ax1.legend(loc="lower right", fontsize=8.5)

        ax2.set_title("Precision-Recall Curve (CIFAKE Official Test 20k)")
        ax2.set_xlabel("Recall")
        ax2.set_ylabel("Precision")
        ax2.grid(alpha=0.35)
        ax2.legend(loc="lower left", fontsize=8.5)

        fig.tight_layout()
        fig.savefig(FIG_DIR / "pr_roc_curves.png")
        plt.close(fig)


def plot_calibration_and_risk_coverage() -> None:
    npz_path = EXP_DIR / "F_NPR_Best" / "official_test_logits.npz"
    eval_path = RES_DIR / "eval_F_NPR_Best.json"
    if not (npz_path.is_file() and eval_path.is_file()):
        return

    data = np.load(npz_path)
    y = data["y_true"]
    logits = data["logits"]
    T = float(data["temperature"][0])
    rep = read_json(eval_path)

    def bin_stats(probs: np.ndarray, n_bins: int = 12):
        conf = np.max(probs, axis=1)
        pred = np.argmax(probs, axis=1)
        acc = (pred == y).astype(np.float64)
        edges = np.linspace(0.5, 1.0, n_bins + 1)
        xs, ys = [], []
        for i in range(n_bins):
            m = (conf >= edges[i]) & (conf <= edges[i + 1] if i == n_bins - 1 else conf < edges[i + 1])
            if np.any(m):
                xs.append(float(np.mean(conf[m])))
                ys.append(float(np.mean(acc[m])))
        return xs, ys

    p_raw = softmax_np(logits)
    p_cal = softmax_np(logits / T)
    x_raw, y_raw = bin_stats(p_raw)
    x_cal, y_cal = bin_stats(p_cal)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=160)
    ax1.plot([0.5, 1.0], [0.5, 1.0], "k--", alpha=0.45, label="Perfect Calibration")
    ax1.plot(x_raw, y_raw, "o-", color="#E45756", label=f"Before (ECE={rep['official_test_raw']['ece']:.4f})")
    ax1.plot(x_cal, y_cal, "s-", color="#4C78A8", label=f"After T={T:.2f} (ECE={rep['official_test_calibrated']['ece']:.4f})")
    ax1.set_title("Reliability Diagram (F_NPR_Best, Official Test)")
    ax1.set_xlabel("Predicted Confidence")
    ax1.set_ylabel("Empirical Accuracy")
    ax1.grid(alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.5)

    curve = rep["policy_val_policy"]["risk_coverage_curve"]
    covs = [r["coverage"] * 100 for r in curve]
    risks = [r["selective_risk"] * 100 for r in curve]
    pt = rep["policy_val_policy"]["selected_policy_point"]
    ax2.plot(covs, risks, lw=2.0, color="#54A24B", label="Val-Policy Risk-Coverage")
    ax2.scatter(
        [pt["coverage"] * 100],
        [pt["selective_risk"] * 100],
        color="#E45756",
        s=65,
        zorder=5,
        label=f"Chosen tau={pt['tau']:.2f} (Cov={pt['coverage']*100:.1f}%, Risk={pt['selective_risk']*100:.2f}%)",
    )
    ax2.set_title("Risk-Coverage Curve (Selective Abstention Policy)")
    ax2.set_xlabel("Coverage (% Auto-Accepted)")
    ax2.set_ylabel("Selective Error Risk (%)")
    ax2.grid(alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "calibration_reliability.png")
    plt.close(fig)


def plot_mirage_robustness() -> None:
    p = RES_DIR / "mirage_generalization.csv"
    if not p.is_file():
        return
    rows = _read_csv(p)
    suites = ["mirage_2200_resized", "mirage_2200_native_crop", "mirage_224_full", "mirage_jpeg70", "mirage_blur"]
    suite_titles = ["MIRAGE-2200\n(Resized)", "MIRAGE-2200\n(Native Crop)", "MIRAGE-224\n(Full 12k)", "MIRAGE-2200\n(JPEG Q=70)", "MIRAGE-2200\n(Blur σ=1.0)"]
    fids = ["F_NPR_Base", "F_NPR_Best", "F_NPR_Robust", "F_NPR_Raw32"]
    present_fids = [f for f in fids if any(r["run_id"] == f for r in rows)]
    if not present_fids:
        return

    lookup = {(r["run_id"], r["mirage_suite"]): (float(r["macro_f1"]) * 100, float(r["auc"]) * 100) for r in rows}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)
    x = np.arange(len(suites))
    w = 0.8 / len(present_fids)
    for idx, fid in enumerate(present_fids):
        offset = (idx - (len(present_fids) - 1) / 2.0) * w
        f1s = [lookup.get((fid, s), (0.0, 0.0))[0] for s in suites]
        aucs = [lookup.get((fid, s), (0.0, 0.0))[1] for s in suites]
        ax1.bar(x + offset, f1s, w, label=fid)
        ax2.bar(x + offset, aucs, w, label=fid)

    for ax, title, ylabel in (
        (ax1, "Cross-Dataset & Degradation Macro-F1 (MIRAGE)", "Macro-F1 (%)"),
        (ax2, "Cross-Dataset & Degradation ROC-AUC (MIRAGE)", "ROC-AUC (%)"),
    ):
        ax.set_xticks(x)
        ax.set_xticklabels(suite_titles, fontsize=8.5)
        ax.set_ylim(0, 105)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "mirage_robustness.png")
    plt.close(fig)


def plot_npr_visualization() -> None:
    pred_csv = EXP_DIR / "F_NPR_Best" / "official_test_predictions.csv"
    if not pred_csv.is_file():
        return
    rows = _read_csv(pred_csv)
    reals = [r for r in rows if int(r["label"]) == 0 and int(r["correct"]) == 1][:2]
    fakes = [r for r in rows if int(r["label"]) == 1 and int(r["correct"]) == 1][:2]
    samples = reals + fakes
    if len(samples) < 4:
        return

    npr_n2 = SingleScaleNPR("nearest", 2)
    npr_b2 = SingleScaleNPR("bilinear", 2)
    npr_n4 = SingleScaleNPR("nearest", 4)

    fig, axes = plt.subplots(4, 4, figsize=(11.5, 11.2), dpi=160)
    col_titles = ["Original RGB", "NPR 2× Nearest (×6)", "NPR 2× Bilinear (×6)", "NPR 4× Nearest (×6)"]
    for c, ct in enumerate(col_titles):
        axes[0, c].set_title(ct, fontsize=10, fontweight="bold")

    for r_idx, row in enumerate(samples):
        with Image.open(row["path"]) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        t = paddle.to_tensor(np.transpose(rgb, (2, 0, 1))[None, ...])
        with paddle.no_grad():
            m_n2 = np.transpose(npr_n2(t).numpy()[0], (1, 2, 0))
            m_b2 = np.transpose(npr_b2(t).numpy()[0], (1, 2, 0))
            m_n4 = np.transpose(npr_n4(t).numpy()[0], (1, 2, 0))

        def vis_res(res: np.ndarray) -> np.ndarray:
            return np.clip(0.5 + res * 6.0, 0.0, 1.0)

        tag = "REAL" if int(row["label"]) == 0 else "FAKE"
        axes[r_idx, 0].imshow(rgb)
        axes[r_idx, 0].set_ylabel(f"{tag}\np_fake={float(row['p_fake']):.3f}", fontsize=9, fontweight="bold")
        axes[r_idx, 1].imshow(vis_res(m_n2))
        axes[r_idx, 2].imshow(vis_res(m_b2))
        axes[r_idx, 3].imshow(vis_res(m_n4))
        for c in range(4):
            axes[r_idx, c].set_xticks([])
            axes[r_idx, c].set_yticks([])

    fig.suptitle("Multi-Scale NPR Neighboring Pixel Residual Visualization (CIFAKE Official Test)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "npr_visualization.png")
    plt.close(fig)


def plot_sample_predictions() -> None:
    pred_csv = EXP_DIR / "F_NPR_Best" / "official_test_predictions.csv"
    if not pred_csv.is_file():
        return
    rows = _read_csv(pred_csv)
    out_dir = FIG_DIR / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)

    correct_real = sorted([r for r in rows if int(r["label"]) == 0 and int(r["correct"]) == 1], key=lambda r: float(r["p_fake"]))[:2]
    correct_fake = sorted([r for r in rows if int(r["label"]) == 1 and int(r["correct"]) == 1], key=lambda r: -float(r["p_fake"]))[:2]
    err_fp = sorted([r for r in rows if int(r["label"]) == 0 and int(r["correct"]) == 0], key=lambda r: -float(r["p_fake"]))[:2]
    err_fn = sorted([r for r in rows if int(r["label"]) == 1 and int(r["correct"]) == 0], key=lambda r: float(r["p_fake"]))[:2]

    chosen = [
        ("sample_01_correct_real.png", correct_real[0] if len(correct_real) > 0 else None),
        ("sample_02_correct_real.png", correct_real[1] if len(correct_real) > 1 else None),
        ("sample_03_correct_fake.png", correct_fake[0] if len(correct_fake) > 0 else None),
        ("sample_04_correct_fake.png", correct_fake[1] if len(correct_fake) > 1 else None),
        ("sample_05_error_fp.png", err_fp[0] if len(err_fp) > 0 else None),
        ("sample_06_error_fp.png", err_fp[1] if len(err_fp) > 1 else None),
        ("sample_07_error_fn.png", err_fn[0] if len(err_fn) > 0 else None),
        ("sample_08_error_fn.png", err_fn[1] if len(err_fn) > 1 else None),
    ]

    npr_op = SingleScaleNPR("nearest", 2)
    for fname, row in chosen:
        if row is None:
            continue
        with Image.open(row["path"]) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        t = paddle.to_tensor(np.transpose(rgb, (2, 0, 1))[None, ...])
        with paddle.no_grad():
            res = np.transpose(npr_op(t).numpy()[0], (1, 2, 0))
        vis = np.clip(0.5 + res * 6.0, 0.0, 1.0)

        t_lbl = "FAKE" if int(row["label"]) == 1 else "REAL"
        p_lbl = "FAKE" if int(row["pred"]) == 1 else "REAL"
        status = "CORRECT" if int(row["correct"]) == 1 else "ERROR"
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.2, 3.2), dpi=150)
        ax1.imshow(rgb)
        ax1.set_title("Input Image")
        ax1.axis("off")
        ax2.imshow(vis)
        ax2.set_title("NPR 2× Residual (×6)")
        ax2.axis("off")
        fig.suptitle(f"[{status}] True={t_lbl} | Pred={p_lbl} | p_fake={float(row['p_fake']):.4f}", fontsize=9.5, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out_dir / fname)
        plt.close(fig)


def generate_all_figures() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_hpo_comparison()
    plot_ablation_architecture()
    plot_training_curves()
    plot_confusion_and_curves()
    plot_calibration_and_risk_coverage()
    plot_mirage_robustness()
    plot_npr_visualization()
    plot_sample_predictions()
    print(f"All figures generated under {FIG_DIR}")


if __name__ == "__main__":
    generate_all_figures()
