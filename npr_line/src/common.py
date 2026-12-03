"""Shared paths, seeding, metrics, calibration, and I/O helpers for TinyJudge NPR line.

PaddlePaddle-only implementation aligned with TinyJudge repository contracts:
  - Input:  RGB float tensor [B, 3, H, W], ImageNet normalized
  - Output: raw logits [B, 2], label 0=REAL, 1=FAKE
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
WORKSPACE_ROOT = REPO_ROOT.parent

# Redirect Paddle & user caches to D-drive workspace cache by default so C-drive stays clean.
DEFAULT_CACHE_ROOT = WORKSPACE_ROOT / ".cache"
PADDLE_HOME = Path(os.environ.get("TINYJUDGE_PADDLE_HOME", str(DEFAULT_CACHE_ROOT / "paddle")))
PADDLE_HOME.mkdir(parents=True, exist_ok=True)
os.environ["PADDLE_HOME"] = str(PADDLE_HOME)
os.environ["USERPROFILE"] = str(PADDLE_HOME)
os.environ["HOME"] = str(PADDLE_HOME)
os.environ["XDG_CACHE_HOME"] = str(DEFAULT_CACHE_ROOT)

DATA_ROOT = Path(os.environ.get("TINYJUDGE_DATA_ROOT", str(WORKSPACE_ROOT / "datasets")))
CIFAKE_DIR = Path(os.environ.get("TINYJUDGE_CIFAKE_DIR", str(DATA_ROOT / "CIFAKE")))
CIFAKE_RAW_DIR = Path(os.environ.get("TINYJUDGE_CIFAKE_RAW_DIR", str(DATA_ROOT / "CIFAKE_raw")))
MIRAGE_DIR = Path(os.environ.get("TINYJUDGE_MIRAGE_DIR", str(DATA_ROOT / "MIRAGE")))

import numpy as np
import paddle
import yaml
from scipy.optimize import minimize
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    paddle.seed(seed)


def get_device() -> str:
    if paddle.device.is_compiled_with_cuda():
        return "gpu:0"
    return "cpu"


def setup_device(prefer_gpu: bool = True) -> str:
    if prefer_gpu and paddle.device.is_compiled_with_cuda():
        paddle.device.set_device("gpu:0")
        return "gpu:0"
    paddle.device.set_device("cpu")
    return "cpu"


def read_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_yaml(path: str | Path, data: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


def write_json(path: str | Path, data: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def config_hash(cfg: dict[str, Any]) -> str:
    payload = json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def softmax_np(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    probs = np.asarray(probs, dtype=np.float64)
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc_bin = float(np.mean(accuracies[mask]))
            conf_bin = float(np.mean(confidences[mask]))
            ece += (cnt / n) * abs(acc_bin - conf_bin)
    return float(ece)


def compute_nll(y_true: np.ndarray, probs: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    p_true = probs[np.arange(len(y_true)), y_true]
    return float(-np.mean(np.log(p_true)))


def compute_brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    p_fake = np.asarray(probs, dtype=np.float64)[:, 1]
    return float(np.mean((p_fake - y_true.astype(np.float64)) ** 2))


def compute_metrics(
    y_true: np.ndarray,
    logits: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    logits = np.asarray(logits, dtype=np.float64)
    probs = softmax_np(logits)
    p_fake = probs[:, 1]
    y_pred = (p_fake >= threshold).astype(np.int64)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    try:
        auc = float(roc_auc_score(y_true, p_fake))
    except ValueError:
        auc = float("nan")

    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "auc": auc,
        "ece": compute_ece(y_true, probs),
        "nll": compute_nll(y_true, probs),
        "brier": compute_brier(y_true, probs),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def fit_temperature(y_true: np.ndarray, logits: np.ndarray) -> dict[str, Any]:
    """Fit post-hoc temperature scaling scalar T > 0 on val_calib logits."""
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    logits = np.asarray(logits, dtype=np.float64)

    def objective(log_t: np.ndarray) -> float:
        t = float(np.exp(log_t[0]))
        probs = softmax_np(logits / t)
        return compute_nll(y_true, probs)

    res = minimize(objective, x0=np.array([0.0]), method="BFGS")
    temperature = float(np.clip(np.exp(res.x[0]), 0.05, 20.0))

    before = compute_metrics(y_true, logits)
    after = compute_metrics(y_true, logits / temperature)
    return {
        "temperature": temperature,
        "calib_before": {
            "ece": before["ece"],
            "nll": before["nll"],
            "brier": before["brier"],
            "accuracy": before["accuracy"],
        },
        "calib_after": {
            "ece": after["ece"],
            "nll": after["nll"],
            "brier": after["brier"],
            "accuracy": after["accuracy"],
        },
    }


def select_policy_threshold(
    y_true: np.ndarray,
    calibrated_logits: np.ndarray,
    target_accepted_acc: float = 0.985,
) -> dict[str, Any]:
    """Select REVIEW confidence margin tau on val_policy and build Risk-Coverage curve.

    Policy rule: if max(p_real, p_fake) >= tau -> ACCEPT, else REVIEW.
    """
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    probs = softmax_np(calibrated_logits)
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    correct = (pred == y_true).astype(np.float64)

    taus = np.round(np.linspace(0.50, 0.99, 50), 4)
    curve = []
    chosen_tau = 0.70
    chosen_row = None

    for tau in taus:
        mask = conf >= tau
        cov = float(np.mean(mask))
        if cov == 0:
            acc_accept = 1.0
            risk = 0.0
        else:
            acc_accept = float(np.mean(correct[mask]))
            risk = 1.0 - acc_accept
        row = {
            "tau": float(tau),
            "coverage": cov,
            "review_rate": 1.0 - cov,
            "accepted_accuracy": acc_accept,
            "selective_risk": risk,
        }
        curve.append(row)
        if chosen_row is None and acc_accept >= target_accepted_acc and cov >= 0.5:
            chosen_tau = float(tau)
            chosen_row = row

    if chosen_row is None:
        # Fallback: pick tau maximizing F1-like balance of coverage and accepted_acc
        best = max(curve, key=lambda r: r["coverage"] * (r["accepted_accuracy"] ** 2))
        chosen_tau = best["tau"]
        chosen_row = best

    return {
        "tau": chosen_tau,
        "target_accepted_acc": target_accepted_acc,
        "selected_policy_point": chosen_row,
        "risk_coverage_curve": curve,
    }


def save_predictions_csv(
    path: str | Path,
    rows: Iterable[dict[str, Any]],
    y_true: np.ndarray,
    logits: np.ndarray,
    temperature: float = 1.0,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    probs = softmax_np(np.asarray(logits, dtype=np.float64) / temperature)
    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["path", "label", "logit_real", "logit_fake", "p_fake", "pred", "correct"]
        )
        for row, yt, lg, pr in zip(rows, y_true, logits, probs):
            pf = float(pr[1])
            pred = 1 if pf >= 0.5 else 0
            writer.writerow(
                [
                    row["path"],
                    int(yt),
                    f"{float(lg[0]):.6f}",
                    f"{float(lg[1]):.6f}",
                    f"{pf:.6f}",
                    pred,
                    int(pred == int(yt)),
                ]
            )


def parameter_count(model: paddle.nn.Layer) -> int:
    return int(sum(int(np.prod(p.shape)) for p in model.parameters()))


def trainable_parameter_count(model: paddle.nn.Layer) -> int:
    return int(
        sum(int(np.prod(p.shape)) for p in model.parameters() if not p.stop_gradient)
    )


def model_size_mb(model: paddle.nn.Layer) -> float:
    return parameter_count(model) * 4.0 / (1024.0 * 1024.0)


def benchmark_latency(
    model: paddle.nn.Layer,
    input_size: int = 224,
    device: str = "gpu:0",
    warmup: int = 10,
    runs: int = 50,
) -> dict[str, Any]:
    prev_device = paddle.device.get_device()
    paddle.device.set_device(device)
    model = model.to(device)
    model.eval()
    x = paddle.randn([1, 3, input_size, input_size], dtype="float32")
    with paddle.no_grad():
        for _ in range(warmup):
            _ = model(x)
            if device.startswith("gpu"):
                paddle.device.synchronize()
        times_ms = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = model(x)
            if device.startswith("gpu"):
                paddle.device.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    paddle.device.set_device(prev_device)
    model = model.to(prev_device)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "device": device,
        "input_size": int(input_size),
        "batch_size": 1,
        "runs": int(runs),
        "latency_ms_p50": float(np.percentile(arr, 50)),
        "latency_ms_mean": float(np.mean(arr)),
        "latency_ms_p95": float(np.percentile(arr, 95)),
    }


def pr_and_roc(y_true: np.ndarray, logits: np.ndarray) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    p_fake = softmax_np(logits)[:, 1]
    prec, rec, _ = precision_recall_curve(y_true, p_fake)
    fpr, tpr, _ = roc_curve(y_true, p_fake)
    return {"precision": prec, "recall": rec, "fpr": fpr, "tpr": tpr}
