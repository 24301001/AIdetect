"""Shared utilities for the D-line MobileNetV3-Small experiments.

This project intentionally uses PaddlePaddle only.  Do not import torch here.
"""
from __future__ import annotations

import csv
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Iterable

# Paddle's dataset helper tries to create ~/.cache/paddle at import time.
# Keep all caches inside the project workspace so the run is self-contained.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
DATA_ROOT = Path(os.environ.get("TINYJUDGE_DATA_ROOT", str(WORKSPACE_ROOT)))
PADDLE_HOME = Path(os.environ.get("TINYJUDGE_PADDLE_HOME", str(DATA_ROOT / ".paddlehome")))
os.environ.setdefault("USERPROFILE", str(PADDLE_HOME))
os.environ.setdefault("HOME", str(PADDLE_HOME))
os.environ.setdefault("OMP_NUM_THREADS", "20")
os.environ.setdefault("MKL_NUM_THREADS", "20")

import numpy as np
import paddle
import yaml
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

DATA_DIR = Path(
    os.environ.get("TINYJUDGE_CIFAKE_DIR", str(DATA_ROOT / "02_数据" / "CIFAKE"))
)
MANIFEST = DATA_DIR / "cifake" / "manifest.csv"
IMAGE_ROOT = DATA_DIR / "cifake_224"
CACHE_DIR = PROJECT_ROOT / "cache"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def ensure_dirs() -> None:
    for p in (CACHE_DIR, EXPERIMENTS_DIR, RESULTS_DIR, FIGURES_DIR, ARTIFACTS_DIR):
        p.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    paddle.seed(seed)


def load_manifest(split: str) -> list[dict[str, Any]]:
    """Load manifest rows and repair B's path mismatch.

    B's manifest says ``cifake/.../0.jpg`` while the actual archive stores
    ``cifake_224/.../0.png``.  Keep the mapping in one place so every
    experiment uses exactly the same files.
    """
    rows: list[dict[str, Any]] = []
    with MANIFEST.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] != split:
                continue
            # B's manifest keeps the original ``cifake/train/...jpg`` path even
            # after moving images into split-specific folders.  Rebuild the
            # actual path from split + label + basename.
            label = int(row["label"])
            class_dir = "REAL" if label == 0 else "FAKE"
            filename = Path(row["file"]).stem + ".png"
            path = IMAGE_ROOT / split / class_dir / filename
            if not path.exists():
                raise FileNotFoundError(f"Manifest path does not exist: {row['file']} -> {path}")
            rows.append(
                {
                    "path": str(path),
                    "label": label,
                    "split": split,
                    "source": row["source"],
                }
            )
    return rows


def stratified_subset(rows: Iterable[dict[str, Any]], per_class: int, seed: int) -> list[dict[str, Any]]:
    """Take an exactly balanced, deterministic subset (per_class per label)."""
    rng = random.Random(seed)
    by_label: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
    for row in rows:
        by_label[int(row["label"])].append(row)
    chosen: list[dict[str, Any]] = []
    for label in (0, 1):
        pool = list(by_label[label])
        rng.shuffle(pool)
        if len(pool) < per_class:
            raise ValueError(f"Not enough images for label={label}: need {per_class}, got {len(pool)}")
        chosen.extend(pool[:per_class])
    rng.shuffle(chosen)
    return chosen


def read_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_yaml(path: str | Path, data: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


def write_json(path: str | Path, data: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    """Binary metrics for label 0=REAL, 1=FAKE."""
    y_true = np.asarray(y_true).astype(int).reshape(-1)
    y_prob = np.asarray(y_prob).astype(np.float32)
    if y_prob.ndim == 2:
        p_fake = y_prob[:, 1]
    else:
        p_fake = y_prob.reshape(-1)
    y_pred = (p_fake >= 0.5).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    try:
        auc = float(roc_auc_score(y_true, p_fake))
    except ValueError:
        auc = float("nan")

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc": auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "n": int(len(y_true)),
    }


def save_predictions(path: str | Path, rows: list[dict[str, Any]], y_true: np.ndarray, y_prob: np.ndarray) -> None:
    """Save one row per validation image for later figures/error analysis."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    p_fake = np.asarray(y_prob)[:, 1]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "p_fake", "pred", "correct"])
        for row, yt, pf in zip(rows, y_true, p_fake):
            pred = 1 if pf >= 0.5 else 0
            writer.writerow([row["path"], int(yt), f"{float(pf):.6f}", pred, int(pred == int(yt))])


def precision_recall(y_true: np.ndarray, y_prob: np.ndarray):
    y_true = np.asarray(y_true).astype(int).reshape(-1)
    p_fake = np.asarray(y_prob)[:, 1]
    return precision_recall_curve(y_true, p_fake)


def model_size_mb(model: paddle.nn.Layer) -> float:
    total = 0
    for p in model.parameters():
        total += int(np.prod(p.shape)) * 4
    return total / (1024 * 1024)


def parameter_count(model: paddle.nn.Layer) -> int:
    return int(sum(int(np.prod(p.shape)) for p in model.parameters()))


def device_name() -> str:
    return str(paddle.device.get_device())


def paddle_version() -> str:
    return str(paddle.__version__)
