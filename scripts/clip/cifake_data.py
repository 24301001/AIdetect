"""Deterministic CIFAKE subset loader for TinyJudge CLIP experiments."""
from pathlib import Path
import json
import zipfile

import numpy as np
import paddle
from paddle.io import DataLoader, Dataset
from PIL import Image

from src.models.clip.preprocessing import preprocess_image


class CIFAKESubset(Dataset):
    def __init__(self, archive, split, samples, image_size=224):
        self.archive = str(archive)
        self.samples = samples
        self.image_size = image_size
        self.split = split

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        member, label, generator = self.samples[index]
        with zipfile.ZipFile(self.archive) as archive:
            with archive.open(member) as stream:
                with Image.open(stream) as image:
                    pixels = preprocess_image(image, self.image_size)
        return {
            "image": paddle.to_tensor(pixels, dtype="float32"),
            "label": paddle.to_tensor(label, dtype="int64"),
            "generator_id": generator,
        }


def build_loaders(config):
    archive = Path(config["dataset_path"])
    if not archive.is_file():
        raise FileNotFoundError("CIFAKE archive not found: {}".format(archive))
    seed = int(config.get("seed", 42))
    train_count = int(config.get("train_samples_per_class", 1024))
    val_count = int(config.get("validation_samples_per_class", 256))
    members = {"train": {0: [], 1: []}, "test": {0: [], 1: []}}
    with zipfile.ZipFile(archive) as source:
        for member in source.namelist():
            path = Path(member)
            parts = [part.lower() for part in path.parts]
            split = next((part for part in parts if part in ("train", "test")), None)
            label_name = next((part for part in parts if part in ("real", "fake")), None)
            if split and label_name and path.suffix.lower() in (".png", ".jpg", ".jpeg"):
                members[split][int(label_name == "fake")].append((member, label_name))

    rng = np.random.default_rng(seed)
    train_samples, val_samples = [], []
    for label in (0, 1):
        train_items = sorted(members["train"][label])
        test_items = sorted(members["test"][label])
        if len(train_items) < train_count or len(test_items) < val_count:
            raise ValueError("CIFAKE split lacks requested class sample count")
        train_indices = rng.choice(len(train_items), train_count, replace=False)
        val_indices = rng.choice(len(test_items), val_count, replace=False)
        train_samples.extend((train_items[i][0], label, train_items[i][1]) for i in train_indices)
        val_samples.extend((test_items[i][0], label, test_items[i][1]) for i in val_indices)
    rng.shuffle(train_samples)
    rng.shuffle(val_samples)
    manifest_path = config.get("sample_manifest")
    if manifest_path:
        manifest = Path(manifest_path)
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps({
            "dataset": "CIFAKE",
            "seed": seed,
            "train": train_samples,
            "validation": val_samples,
        }, indent=2), encoding="utf-8")
    image_size = int(config.get("input_size", 224))
    train = CIFAKESubset(archive, "train", train_samples, image_size)
    validation = CIFAKESubset(archive, "validation", val_samples, image_size)
    return (DataLoader(train, batch_size=int(config.get("batch_size", 32)), shuffle=True, num_workers=0),
            DataLoader(validation, batch_size=int(config.get("batch_size", 32)), shuffle=False, num_workers=0))
