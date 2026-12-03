"""TinyJudge C/F 共用：二分类指标（纯 numpy 实现，无 sklearn 依赖）。

约定：正类 = FAKE(1)，负类 = REAL(0)；p_fake = P(FAKE)。
指标：Accuracy / Error Rate / Precision / Recall / Specificity / F1 /
     Macro-F1 / Balanced Acc / G-means / MCC / AUC / Youden J / 混淆矩阵
"""
import numpy as np


def confusion_matrix(y_true, y_pred):
    """返回 dict(tn, fp, fn, tp)，FAKE 为正类。"""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def auc_score(y_true, y_prob):
    """AUC，基于秩统计（Mann-Whitney U），O(n log n)。"""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    pos = y_prob[y_true == 1]
    neg = y_prob[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(y_prob, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_prob) + 1)
    # 处理并列值：取平均秩
    sorted_p = y_prob[order]
    i = 0
    while i < len(sorted_p):
        j = i
        while j + 1 < len(sorted_p) and sorted_p[j + 1] == sorted_p[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    u = ranks[y_true == 1].sum() - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def roc_curve(y_true, y_prob, n_points=200):
    """返回 (fpr, tpr, thresholds)。"""
    thresholds = np.linspace(0.0, 1.0, n_points)
    fpr, tpr = [], []
    y_true = np.asarray(y_true).astype(int)
    n_pos = max((y_true == 1).sum(), 1)
    n_neg = max((y_true == 0).sum(), 1)
    for t in thresholds:
        pred = (np.asarray(y_prob) >= t).astype(int)
        tpr.append(((y_true == 1) & (pred == 1)).sum() / n_pos)
        fpr.append(((y_true == 0) & (pred == 1)).sum() / n_neg)
    return np.asarray(fpr), np.asarray(tpr), thresholds


def pr_curve(y_true, y_prob, n_points=200):
    """返回 (precision, recall, thresholds)，阈值取所有唯一分数、按置信度降序累计。

    与 sklearn.precision_recall_curve 口径一致，而不是 0~1 均匀网格：
    softmax 在 float32 下容易饱和到接近 1，均匀网格会从 t=1（无任何预测，
    P=R=0）直接跳到 t=0.995，在 PR 图前端画出一条虚假的陡升直线。
    n_points 仅为兼容旧调用保留，不参与计算。
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    n_pos = max(int((y_true == 1).sum()), 1)

    order = np.argsort(-y_prob, kind="mergesort")  # 稳定排序，同分样本连续
    y_sorted, p_sorted = y_true[order], y_prob[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    # 同一分数的样本必须一次性全部计入，只保留每组的最后一个位置
    group_end = np.r_[np.diff(p_sorted) != 0, True]
    tp, fp, thresholds = tp[group_end], fp[group_end], p_sorted[group_end]
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / n_pos
    return precision, recall, thresholds


def average_precision(y_true, y_prob):
    """AP（PR 曲线下面积，阶梯积分），供 PR 图标注。"""
    precision, recall, _ = pr_curve(y_true, y_prob)
    # recall 随阈值降低单调不减；从 recall=0 起累加 (Δrecall × precision)
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def confidence_curves(y_true, y_prob, n_points=200):
    """对标 yolov5 P_curve / R_curve：x=置信度阈值，y=Precision / Recall。

    返回 (conf, precision, recall)。无任何预测（t=1 且无饱和样本）时，
    按"没有假阳性"约定 precision 取 1.0，与 yolov5 的呈现一致。
    """
    conf = np.linspace(0.0, 1.0, n_points)
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    n_pos = max(int((y_true == 1).sum()), 1)
    precisions, recalls = [], []
    for t in conf:
        pred = (y_prob >= t).astype(int)
        tp = int(((y_true == 1) & (pred == 1)).sum())
        fp = int(((y_true == 0) & (pred == 1)).sum())
        precisions.append(tp / (tp + fp) if (tp + fp) > 0 else 1.0)
        recalls.append(tp / n_pos)
    return conf, np.asarray(precisions), np.asarray(recalls)


def f1_curve(y_true, y_prob, n_points=200):
    """返回 (f1_list, thresholds)，以及使 F1 最大的阈值。"""
    thresholds = np.linspace(0.0, 1.0, n_points)
    f1s = []
    y_true = np.asarray(y_true).astype(int)
    for t in thresholds:
        m = binary_metrics(y_true, np.asarray(y_prob), threshold=float(t))
        f1s.append(m["f1"])
    f1s = np.asarray(f1s)
    best_t = float(thresholds[int(np.argmax(f1s))])
    return f1s, thresholds, best_t


def binary_metrics(y_true, y_prob, threshold=0.5):
    """一套完整二分类指标。

    Args:
        y_true: 0=REAL / 1=FAKE
        y_prob: P(FAKE) 概率
        threshold: 判定 FAKE 的概率阈值
    Returns:
        dict，混淆矩阵以嵌套 dict 形式给出
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(int)
    n = len(y_true)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm["tn"], cm["fp"], cm["fn"], cm["tp"]

    acc = (tp + tn) / max(n, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)  # FAKE 召回率（查全假图）
    specificity = tn / max(tn + fp, 1)  # REAL 召回率
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    # 每类 F1（用于 Macro-F1）
    p_real = tn / max(tn + fn, 1)
    r_real = tn / max(tn + fp, 1)
    f1_real = 2 * p_real * r_real / max(p_real + r_real, 1e-12)
    macro_f1 = (f1 + f1_real) / 2

    gmeans = float(np.sqrt(recall * specificity))
    denom = np.sqrt(
        (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    )
    mcc = (tp * tn - fp * fn) / max(denom, 1e-12)

    return {
        "threshold": float(threshold),
        "n": n,
        "accuracy": float(acc),
        "error_rate": float(1.0 - acc),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "macro_f1": float(macro_f1),
        "balanced_accuracy": float((recall + specificity) / 2),
        "gmeans": gmeans,
        "mcc": float(mcc),
        "auc": auc_score(y_true, y_prob),
        "youden_j": float(recall + specificity - 1),
        "confusion_matrix": cm,
        "per_class": {
            "FAKE": {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn},
            "REAL": {"precision": p_real, "recall": r_real, "f1": f1_real, "support": tn + fp},
        },
    }


def format_metrics(m):
    """把指标 dict 格式化为可读文本。"""
    cm = m["confusion_matrix"]
    lines = [
        f"n={m['n']}  threshold={m['threshold']:.3f}",
        f"Accuracy={m['accuracy']:.4f}  ErrorRate={m['error_rate']:.4f}  "
        f"MacroF1={m['macro_f1']:.4f}  AUC={m['auc']:.4f}",
        f"G-means={m['gmeans']:.4f}  MCC={m['mcc']:.4f}  "
        f"BalancedAcc={m['balanced_accuracy']:.4f}  YoudenJ={m['youden_j']:.4f}",
        f"FAKE: P={m['per_class']['FAKE']['precision']:.4f} "
        f"R={m['per_class']['FAKE']['recall']:.4f} "
        f"F1={m['per_class']['FAKE']['f1']:.4f}",
        f"REAL: P={m['per_class']['REAL']['precision']:.4f} "
        f"R={m['per_class']['REAL']['recall']:.4f} "
        f"F1={m['per_class']['REAL']['f1']:.4f}",
        f"Confusion (rows=true, cols=pred) [REAL, FAKE]: "
        f"TN={cm['tn']} FP={cm['fp']} FN={cm['fn']} TP={cm['tp']}",
    ]
    return "\n".join(lines)
