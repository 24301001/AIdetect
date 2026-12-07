"""Read original images directly from ZIP without creating 120,000 files."""
import csv
import hashlib
from collections import Counter
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image

from src.augmentation import ControlledJPEGBlur, preprocess, sample_seed

SPLITS = ("train", "val_select", "val_calib", "val_policy", "official_test")


def read_manifest(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("empty manifest")
    seen = set()
    for row in rows:
        row["path"] = row.get("path") or row.get("file", "")
        row["sample_id"] = row.get("sample_id") or row["path"]
        row["split"] = row["split"].lower().replace("-", "_")
        row["label"] = int(row["label"])
        if row["split"] not in SPLITS or row["label"] not in (0, 1):
            raise ValueError(f"invalid split/label: {row}")
        p = PurePosixPath(row["path"].replace("\\", "/"))
        if not row["path"] or p.is_absolute() or ".." in p.parts or ":" in str(p):
            raise ValueError("manifest paths must be safe relative paths")
        row["path"] = p.as_posix()
        if row["sample_id"] in seen:
            raise ValueError("duplicate sample_id")
        seen.add(row["sample_id"])
    return rows


def choose_rows(rows, split, per_class=None, seed=42):
    selected = [r for r in rows if r["split"] == split]
    if per_class is not None:
        if per_class <= 0:
            raise ValueError("per_class must be positive")
        result = []
        for label in (0, 1):
            pool = [r for r in selected if r["label"] == label]
            pool.sort(key=lambda r: sample_seed(seed, 0, r["sample_id"], "subset"))
            result.extend(pool[:per_class])
        selected = result
    if set(Counter(r["label"] for r in selected)) != {0, 1}:
        raise ValueError(f"split {split} must contain both classes")
    return sorted(selected, key=lambda r: r["sample_id"])


class ImageStore:
    def __init__(self, root=None, archive=None):
        if (root is None) == (archive is None):
            raise ValueError("specify exactly one of data root or raw ZIP")
        self.root = Path(root).resolve() if root else None
        self.archive = str(Path(archive).resolve()) if archive else None
        self._zip = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_zip"] = None  # Each spawned DataLoader worker owns its ZIP handle.
        return state

    def read_bytes(self, path):
        if self.archive:
            if self._zip is None:
                self._zip = ZipFile(self.archive)
            return self._zip.read(path)
        target = (self.root / path).resolve()
        if self.root not in target.parents:
            raise ValueError("image path escapes root")
        return target.read_bytes()

    def image(self, path):
        with Image.open(BytesIO(self.read_bytes(path))) as im:
            return im.convert("RGB").copy()

    def close(self):
        if self._zip is not None:
            self._zip.close()
            self._zip = None


def audit_source(rows, store):
    """Verify bytes used by this run against the prepared original-image hashes."""
    for row in rows:
        expected = row.get("sha256", "")
        if len(expected) != 64:
            raise ValueError("prepared manifest must contain original SHA256 for every image")
        if hashlib.sha256(store.read_bytes(row["path"])).hexdigest() != expected:
            raise ValueError(f"image differs from the manifest: {row['path']}")


class ManifestDataset:
    """Map-style dataset accepted by Paddle DataLoader; no Paddle import for audits."""
    def __init__(self, rows, store, data_config, seed=42, epoch=0,
                 augmentation=None, training=False, condition=None, stage=None):
        self.rows, self.store, self.cfg = list(rows), store, data_config
        self.seed, self.epoch, self.training = seed, epoch, training
        self.augmentation = ControlledJPEGBlur(**augmentation) if augmentation else None
        self.condition, self.stage = condition, stage or data_config["corruption_stage"]
        self.order = np.arange(len(rows))
        if training:
            np.random.RandomState(seed + epoch).shuffle(self.order)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[int(self.order[index])]
        image = self.store.image(row["path"])
        x = preprocess(image, self.cfg["resize_short"], self.cfg["crop_size"],
                       hflip=self.training and self.cfg["hflip"],
                       geometry_seed=sample_seed(self.seed, self.epoch, row["sample_id"], "geometry"),
                       augmentation=self.augmentation,
                       augmentation_seed=sample_seed(self.seed, self.epoch, row["sample_id"], "jpeg_blur"),
                       condition=self.condition, corruption_stage=self.stage)
        return x, np.int64(row["label"]), row["sample_id"]

