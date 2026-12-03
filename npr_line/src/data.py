"""Datasets and DataLoaders for CIFAKE-224, CIFAKE-raw32 (sha256-aligned), and MIRAGE.

Strict data discipline:
  - Uses hjy's deduplicated CIFAKE manifest.csv (118,702 rows across 5 splits).
  - Resolves manifest paths (`cifake/train/REAL/0.jpg`) to actual 224 PNG files
    (`cifake_224/{split}/{REAL|FAKE}/{stem}.png`).
  - Aligns CIFAKE_raw (original 32x32 JPGs) by exact SHA-256 against manifest.csv so
    native 32x32 ablation has zero train/val/test leakage and identical split counts.
  - Supports MIRAGE balanced 2200 (original bytes & 224), MIRAGE full 12,059, and
    MIRAGE degraded (jpeg70 & blur sigma=1.0).
"""
from __future__ import annotations

import concurrent.futures
import csv
import io
import math
import queue
import threading
from pathlib import Path
from typing import Any

import numpy as np
import paddle
from PIL import Image, ImageFilter

from .common import (
    CIFAKE_DIR,
    CIFAKE_RAW_DIR,
    MEAN,
    MIRAGE_DIR,
    STD,
    sha256_file,
)


def _find_subdir(root: Path, candidates: tuple[str, ...]) -> Path:
    for rel in candidates:
        p = root / rel
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Could not find any of {candidates} under {root}. "
        f"Check TINYJUDGE_DATA_ROOT / dataset extraction."
    )


def load_cifake_224_rows(
    split: str,
    cifake_dir: Path | None = None,
) -> list[dict[str, Any]]:
    base = Path(cifake_dir) if cifake_dir is not None else CIFAKE_DIR
    manifest_path = _find_subdir(base, ("cifake/manifest.csv", "manifest.csv"))
    image_root = _find_subdir(base, ("cifake_224", "TinyJudge_CIFAKE_224/cifake_224"))

    rows: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            if r["split"] != split:
                continue
            label = int(r["label"])
            cls_dir = "FAKE" if label == 1 else "REAL"
            stem = Path(r["file"]).stem
            img_path = image_root / split / cls_dir / f"{stem}.png"
            rows.append(
                {
                    "path": str(img_path),
                    "label": label,
                    "split": split,
                    "sha256": r["sha256"],
                    "source": r.get("source", cls_dir.lower()),
                }
            )
    if not rows:
        raise RuntimeError(f"No rows found for split='{split}' in {manifest_path}")
    # Sanity-check first image exists
    if not Path(rows[0]["path"]).is_file():
        raise FileNotFoundError(f"Expected CIFAKE 224 image not found: {rows[0]['path']}")
    return rows


def build_or_load_raw32_index(
    cifake_dir: Path | None = None,
    cifake_raw_dir: Path | None = None,
) -> Path:
    """Create a cached CSV mapping hjy's deduplicated manifest onto raw 32x32 JPG paths."""
    base_224 = Path(cifake_dir) if cifake_dir is not None else CIFAKE_DIR
    base_raw = Path(cifake_raw_dir) if cifake_raw_dir is not None else CIFAKE_RAW_DIR
    cache_csv = base_raw / "manifest_raw32_aligned.csv"
    if cache_csv.is_file():
        return cache_csv

    manifest_path = _find_subdir(base_224, ("cifake/manifest.csv", "manifest.csv"))

    # Scan raw 32x32 JPGs and index both by relative key and by sha256
    # Raw structure: train/REAL/*.jpg, train/FAKE/*.jpg, test/REAL/*.jpg, test/FAKE/*.jpg
    raw_train_root = _find_subdir(base_raw, ("train", "CIFAKE_raw/train"))
    raw_root = raw_train_root.parent

    # Fast path: manifest `file` is like `cifake/train/REAL/0.jpg` or `cifake/test/FAKE/12.jpg`
    # Verify sha256 match on first 50 rows; fall back to full sha256 scan only if needed.
    manifest_rows = []
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            manifest_rows.append(r)

    def resolve_direct(rel_file: str) -> Path:
        parts = Path(rel_file.replace("\\", "/")).parts
        if parts[0].lower() == "cifake":
            parts = parts[1:]
        return raw_root.joinpath(*parts)

    direct_ok = True
    for r in manifest_rows[:50]:
        p = resolve_direct(r["file"])
        if not p.is_file() or sha256_file(p) != r["sha256"]:
            direct_ok = False
            break

    aligned: list[dict[str, str]] = []
    if direct_ok:
        for r in manifest_rows:
            p = resolve_direct(r["file"])
            if not p.is_file():
                raise FileNotFoundError(f"Missing raw32 file: {p}")
            aligned.append(
                {
                    "path": str(p),
                    "label": r["label"],
                    "split": r["split"],
                    "sha256": r["sha256"],
                    "source": r.get("source", ""),
                }
            )
    else:
        # Full SHA-256 index fallback (keeps train/test separated to avoid cross-split collision)
        train_hash_map: dict[str, Path] = {}
        test_hash_map: dict[str, Path] = {}
        for sub, mp in (("train", train_hash_map), ("test", test_hash_map)):
            for jpg in (raw_root / sub).rglob("*.jpg"):
                h = sha256_file(jpg)
                mp.setdefault(h, jpg)
        for r in manifest_rows:
            mp = test_hash_map if r["split"] == "official_test" else train_hash_map
            p = mp.get(r["sha256"])
            if p is None:
                raise FileNotFoundError(f"Could not match sha256 {r['sha256']} in {raw_root}")
            aligned.append(
                {
                    "path": str(p),
                    "label": r["label"],
                    "split": r["split"],
                    "sha256": r["sha256"],
                    "source": r.get("source", ""),
                }
            )

    with cache_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "split", "sha256", "source"])
        writer.writeheader()
        writer.writerows(aligned)
    return cache_csv


def load_cifake_raw32_rows(
    split: str,
    cifake_dir: Path | None = None,
    cifake_raw_dir: Path | None = None,
) -> list[dict[str, Any]]:
    cache_csv = build_or_load_raw32_index(cifake_dir, cifake_raw_dir)
    rows: list[dict[str, Any]] = []
    with cache_csv.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] == split:
                rows.append(
                    {
                        "path": r["path"],
                        "label": int(r["label"]),
                        "split": split,
                        "sha256": r["sha256"],
                        "source": r["source"],
                    }
                )
    if not rows:
        raise RuntimeError(f"No raw32 rows for split='{split}'")
    return rows


def load_mirage_rows(
    subset: str,
    mirage_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Load MIRAGE evaluation subsets delivered by hjy.

    Supported subsets:
      - mirage_2200        : 2,200 balanced original-byte JPEGs (1,100 REAL / 1,100 FAKE)
      - mirage_224         : 12,059 deduplicated 224 PNGs (1,391 REAL / 10,668 FAKE)
      - mirage_jpeg70      : 2,200 JPEG quality-70 degraded images
      - mirage_blur        : 2,200 Gaussian blur sigma=1.0 degraded images
    """
    base = Path(mirage_dir) if mirage_dir is not None else MIRAGE_DIR
    # Handle possible extra nesting folder inside zip
    if not (base / "mirage_2200").exists():
        for child in base.iterdir():
            if child.is_dir() and (child / "mirage_2200").exists():
                base = child
                break

    def scan_class_dirs(root: Path) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for cls_name, label in (("REAL", 0), ("FAKE", 1)):
            cls_dir = root / cls_name
            if not cls_dir.is_dir():
                raise FileNotFoundError(f"Missing class folder: {cls_dir}")
            files = sorted(
                [p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
            )
            for p in files:
                rows.append({"path": str(p), "label": label, "split": subset, "source": cls_name.lower()})
        return rows

    if subset == "mirage_2200":
        return scan_class_dirs(base / "mirage_2200")
    if subset == "mirage_224":
        return scan_class_dirs(base / "mirage_224")
    if subset == "mirage_jpeg70":
        return scan_class_dirs(base / "mirage_2200_degraded" / "jpeg70")
    if subset == "mirage_blur":
        return scan_class_dirs(base / "mirage_2200_degraded" / "blur")
    raise ValueError(f"Unknown MIRAGE subset: {subset}")


def sample_balanced_rows(
    rows: list[dict[str, Any]],
    per_class: int | None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    if per_class is None or per_class <= 0:
        return list(rows)
    rng = np.random.default_rng(seed)
    real = [r for r in rows if int(r["label"]) == 0]
    fake = [r for r in rows if int(r["label"]) == 1]
    n_real = min(per_class, len(real))
    n_fake = min(per_class, len(fake))
    idx_real = rng.choice(len(real), size=n_real, replace=False)
    idx_fake = rng.choice(len(fake), size=n_fake, replace=False)
    sampled = [real[i] for i in sorted(idx_real)] + [fake[i] for i in sorted(idx_fake)]
    rng.shuffle(sampled)
    return sampled


def _apply_jpeg_blur_aug(img: Image.Image, rng: np.random.Generator, prob: float = 0.3) -> Image.Image:
    """CNNSpot-style controlled online JPEG compression + Gaussian blur augmentation."""
    if rng.random() < prob:
        sigma = float(rng.uniform(0.5, 1.5))
        img = img.filter(ImageFilter.GaussianBlur(radius=sigma))
    if rng.random() < prob:
        quality = int(rng.integers(65, 96))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
        img.load()
    return img


class ImageFileDataset(paddle.io.Dataset):
    """Flexible Paddle Dataset supporting disk loading or RAM caching (for raw32)."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        train: bool = False,
        input_size: int | None = 224,
        resize_mode: str = "center_crop_or_resize",
        augmentation: str = "basic",
        aug_prob: float = 0.3,
        seed: int = 42,
        cache_in_ram: bool = False,
    ) -> None:
        super().__init__()
        self.rows = rows
        self.train = bool(train)
        self.input_size = int(input_size) if input_size is not None else None
        self.resize_mode = resize_mode
        self.augmentation = augmentation
        self.aug_prob = float(aug_prob)
        self.seed = int(seed)
        self._cached_imgs: list[np.ndarray] | None = None

        if cache_in_ram:
            imgs = []
            for r in rows:
                with Image.open(r["path"]) as im:
                    imgs.append(np.asarray(im.convert("RGB"), dtype=np.uint8))
            self._cached_imgs = imgs

    def __len__(self) -> int:
        return len(self.rows)

    def _prepare_pil(self, img: Image.Image) -> Image.Image:
        if self.input_size is None:
            return img
        w, h = img.size
        target = self.input_size
        if w == target and h == target:
            return img
        if self.resize_mode == "native_crop":
            # Avoid interpolating images larger than target; center-crop directly to preserve native pixels
            if w >= target and h >= target:
                left = (w - target) // 2
                top = (h - target) // 2
                return img.crop((left, top, left + target, top + target))
            # If smaller than target, pad minimally or resize only when forced
            return img.resize((target, target), Image.Resampling.BICUBIC)
        # Standard tinyjudge 224 resize
        return img.resize((target, target), Image.Resampling.BICUBIC)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.int64]:
        row = self.rows[index]
        if self._cached_imgs is not None:
            img = Image.fromarray(self._cached_imgs[index])
        else:
            with Image.open(row["path"]) as im:
                img = im.convert("RGB")
                img.load()

        img = self._prepare_pil(img)

        if self.train:
            rng = np.random.default_rng()
            if rng.random() < 0.5:
                img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if self.augmentation == "jpeg_blur":
                img = _apply_jpeg_blur_aug(img, rng, prob=self.aug_prob)

        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - MEAN) / STD
        arr = np.transpose(arr, (2, 0, 1)).astype(np.float32)
        return arr, np.int64(row["label"])


class ThreadedBatchLoader:
    """Windows-friendly multi-threaded batch prefetcher for Pillow PNG decoding.

    PaddlePaddle's DataLoader disables multiprocessing on Windows (`num_workers=0`),
    causing single-threaded PNG decode stalls. Because Pillow's C libpng/libjpeg
    decoders release the GIL, decoding batches on worker threads overlaps I/O with
    RTX 4060 GPU execution using <50 MB prefetch memory.
    """

    def __init__(
        self,
        dataset: ImageFileDataset,
        *,
        batch_size: int,
        shuffle: bool,
        seed: int = 42,
        num_threads: int = 8,
        prefetch_batches: int = 3,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.num_threads = max(1, int(num_threads))
        self.prefetch_batches = max(1, int(prefetch_batches))
        self._epoch = 0

    def __len__(self) -> int:
        return math.ceil(len(self.dataset) / self.batch_size)

    def __iter__(self):
        n = len(self.dataset)
        indices = np.arange(n, dtype=np.int64)
        if self.shuffle:
            rng = np.random.default_rng(self.seed + self._epoch)
            rng.shuffle(indices)
        self._epoch += 1

        batches = [
            indices[i : i + self.batch_size]
            for i in range(0, n, self.batch_size)
        ]

        q: queue.Queue = queue.Queue(maxsize=self.prefetch_batches)
        sentinel = object()
        stop_event = threading.Event()

        def producer() -> None:
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=self.num_threads) as pool:
                    for idxs in batches:
                        if stop_event.is_set():
                            break
                        items = list(pool.map(self.dataset.__getitem__, idxs.tolist()))
                        xs = np.stack([it[0] for it in items], axis=0)
                        ys = np.asarray([it[1] for it in items], dtype=np.int64)
                        q.put((xs, ys))
            except Exception as exc:
                q.put(exc)
            finally:
                q.put(sentinel)

        t = threading.Thread(target=producer, daemon=True)
        t.start()
        try:
            while True:
                item = q.get()
                if item is sentinel:
                    break
                if isinstance(item, Exception):
                    raise item
                xs, ys = item
                yield paddle.to_tensor(xs), paddle.to_tensor(ys)
        finally:
            stop_event.set()
            t.join(timeout=5.0)


def make_loader(
    rows: list[dict[str, Any]],
    *,
    train: bool,
    batch_size: int,
    input_size: int | None = 224,
    resize_mode: str = "center_crop_or_resize",
    augmentation: str = "basic",
    aug_prob: float = 0.3,
    seed: int = 42,
    num_workers: int = 8,
    cache_in_ram: bool = False,
):
    ds = ImageFileDataset(
        rows,
        train=train,
        input_size=input_size,
        resize_mode=resize_mode,
        augmentation=augmentation,
        aug_prob=aug_prob,
        seed=seed,
        cache_in_ram=cache_in_ram,
    )
    if not cache_in_ram and int(num_workers) > 0:
        return ThreadedBatchLoader(
            ds,
            batch_size=int(batch_size),
            shuffle=bool(train),
            seed=seed,
            num_threads=18,
            prefetch_batches=4,
        )
    return paddle.io.DataLoader(
        ds,
        batch_size=int(batch_size),
        shuffle=bool(train),
        num_workers=0,
        drop_last=False,
        return_list=True,
    )
