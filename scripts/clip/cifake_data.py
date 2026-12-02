"""Deterministic CIFAKE subset loader for TinyJudge CLIP experiments."""
from pathlib import Path
from io import BytesIO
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
        self.parquet_tables = {}
        for source, _, _ in samples:
            if source[0] == "parquet" and source[1] not in self.parquet_tables:
                import pyarrow.parquet as parquet
                self.parquet_tables[source[1]] = parquet.read_table(source[1], columns=["image"])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        source, label, generator = self.samples[index]
        if source[0] == "parquet":
            row = self.parquet_tables[source[1]].slice(source[2], 1).to_pylist()[0]
            image_bytes = row["image"].get("bytes")
            with Image.open(BytesIO(image_bytes)) as image:
                pixels = preprocess_image(image, self.image_size)
        else:
            with zipfile.ZipFile(self.archive) as archive:
                with archive.open(source[1]) as stream:
                    with Image.open(stream) as image:
                        pixels = preprocess_image(image, self.image_size)
        return {
            "image": paddle.to_tensor(pixels, dtype="float32"),
            "label": paddle.to_tensor(label, dtype="int64"),
            "generator_id": generator,
        }


def build_loaders(config):
    archive = Path(config["dataset_path"])
    if not archive.exists():
        raise FileNotFoundError("CIFAKE archive not found: {}".format(archive))
    seed = int(config.get("seed", 42))
    train_count = int(config.get("train_samples_per_class", 1024))
    val_count = int(config.get("validation_samples_per_class", 256))
    members = {"train": {0: [], 1: []}, "test": {0: [], 1: []}}
    if archive.is_dir():
        import pyarrow.parquet as parquet
        for split, filename in (("train", "train-00000-of-00001.parquet"),
                                ("test", "test-00000-of-00001.parquet")):
            path = archive / filename
            if not path.is_file():
                continue
            labels = parquet.read_table(path, columns=["label"])["label"].to_pylist()
            for row_index, hf_label in enumerate(labels):
                label = 1 - int(hf_label)
                members[split][label].append((("parquet", str(path), row_index), "fake" if label else "real"))
    else:
        with zipfile.ZipFile(archive) as source:
            for member in source.namelist():
                path = Path(member)
                parts = [part.lower() for part in path.parts]
                split = next((part for part in parts if part in ("train", "test")), None)
                label_name = next((part for part in parts if part in ("real", "fake")), None)
                if split and label_name and path.suffix.lower() in (".png", ".jpg", ".jpeg"):
                    members[split][int(label_name == "fake")].append((("zip", member), label_name))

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
