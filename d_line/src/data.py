"""Cached, deterministic data pipeline for CIFAKE 224.

The CPU-only reproduction caches a fixed subset as uint8 arrays.  This keeps
all 12 tuning runs on exactly the same images and removes repeated PNG decode
cost.  The official configuration still uses 224x224; this CPU run uses a
smaller 160x160 input and is labelled as a reduced-budget reproduction.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .common import CACHE_DIR, MEAN, STD, read_yaml

import numpy as np
import paddle
from PIL import Image


def _cache_key(split: str, per_class: int, size: int, seed: int) -> str:
    raw = f"{split}|{per_class}|{size}|{seed}|v1"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def build_or_load_cache(
    rows: list[dict[str, Any]],
    split: str,
    per_class: int,
    size: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return uint8 arrays [N, size, size, 3] and int64 labels."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = _cache_key(split, per_class, size, seed)
    path = CACHE_DIR / f"{split}_pc{per_class}_s{size}_{key}.npz"
    if path.exists():
        data = np.load(path)
        return data["x"], data["y"]

    xs: list[np.ndarray] = []
    ys: list[int] = []
    for i, row in enumerate(rows):
        with Image.open(row["path"]) as im:
            im = im.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
            arr = np.asarray(im, dtype=np.uint8)
        xs.append(arr)
        ys.append(int(row["label"]))
        if (i + 1) % 500 == 0:
            print(f"  cached {i + 1}/{len(rows)} images", flush=True)
    x = np.stack(xs, axis=0)
    y = np.asarray(ys, dtype=np.int64)
    np.savez_compressed(path, x=x, y=y)
    print(f"  cache written: {path} x={x.shape}", flush=True)
    return x, y


class CachedCifake(paddle.io.Dataset):
    """Dataset over cached uint8 arrays with light numpy augmentation."""

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        train: bool,
        input_size: int = 160,
        augmentation: str = "basic",
        seed: int = 42,
    ) -> None:
        self.x = x
        self.y = y
        self.train = train
        self.input_size = int(input_size)
        self.augmentation = augmentation
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def _crop(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        if h < self.input_size or w < self.input_size:
            raise ValueError(f"Cache image {img.shape} smaller than input {self.input_size}")
        if self.train:
            dy = int(self.rng.integers(0, h - self.input_size + 1))
            dx = int(self.rng.integers(0, w - self.input_size + 1))
        else:
            dy = (h - self.input_size) // 2
            dx = (w - self.input_size) // 2
        return img[dy : dy + self.input_size, dx : dx + self.input_size, :]

    def _color_jitter(self, img: np.ndarray) -> np.ndarray:
        # Lightweight brightness/contrast/saturation jitter.  This is the M11
        # factor; it is not applied to M00-M10.
        out = img.astype(np.float32) / 255.0
        brightness = float(self.rng.uniform(0.85, 1.15))
        contrast = float(self.rng.uniform(0.85, 1.15))
        saturation = float(self.rng.uniform(0.85, 1.15))
        out = out * brightness
        mean = out.mean(axis=(0, 1), keepdims=True)
        out = (out - mean) * contrast + mean
        gray = out.mean(axis=2, keepdims=True)
        out = gray + (out - gray) * saturation
        return np.clip(out * 255.0, 0, 255).astype(np.uint8)

    def __getitem__(self, index: int):
        img = self._crop(self.x[index])
        if self.train:
            if bool(self.rng.integers(0, 2)):
                img = img[:, ::-1, :]
            if self.augmentation == "colorjitter":
                img = self._color_jitter(img)
        arr = img.astype(np.float32) / 255.0
        arr = (arr - MEAN) / STD
        arr = np.transpose(arr, (2, 0, 1))
        return arr.astype(np.float32), np.int64(self.y[index])


def make_loader(
    x: np.ndarray,
    y: np.ndarray,
    train: bool,
    batch_size: int,
    input_size: int,
    augmentation: str,
    seed: int,
) -> paddle.io.DataLoader:
    ds = CachedCifake(x, y, train=train, input_size=input_size, augmentation=augmentation, seed=seed)
    return paddle.io.DataLoader(
        ds,
        batch_size=int(batch_size),
        shuffle=bool(train),
        num_workers=0,
        drop_last=False,
        return_list=True,
    )


def make_preview_loader(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    input_size: int,
) -> paddle.io.DataLoader:
    ds = CachedCifake(x, y, train=False, input_size=input_size, augmentation="none", seed=0)
    return paddle.io.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False)
