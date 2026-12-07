"""Critical scientific controls and data-integrity checks, runnable without Paddle."""
import copy
import csv
import hashlib
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
from PIL import Image

from src.augmentation import ControlledJPEGBlur, corrupt, preprocess
from src.data.enhancement_data import choose_rows, read_manifest, ImageStore, audit_source
from src.eval.enhancement_metrics import classification_metrics
from src.experiment_io import file_hash, object_hash, write_json
from scripts.evaluate_enhancement import verify_pair, conditions
from scripts.prepare_enhancement_data import audit_splits, map_team


class ExperimentControls(unittest.TestCase):
    def setUp(self):
        self.image = Image.fromarray(np.random.RandomState(42).randint(0, 256, (32, 32, 3), dtype=np.uint8))

    def test_zero_treatment_does_not_change_common_geometry(self):
        empty_treatment = ControlledJPEGBlur(jpeg_probability=0, blur_probability=0)
        for geometry_seed in range(12):
            a = preprocess(self.image, hflip=True, geometry_seed=geometry_seed)
            b = preprocess(self.image, hflip=True, geometry_seed=geometry_seed,
                           augmentation=empty_treatment, augmentation_seed=999)
            np.testing.assert_array_equal(a, b)
        self.assertEqual(a.shape, (3, 224, 224))
        self.assertEqual(a.dtype, np.float32)

    def test_treatment_repeats_without_mutating_original(self):
        before = np.asarray(self.image).copy()
        treatment = ControlledJPEGBlur(jpeg_probability=1, blur_probability=1)
        a = np.asarray(treatment(self.image, random.Random(10)))
        b = np.asarray(treatment(self.image, random.Random(10)))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(np.asarray(self.image), before)
        self.assertFalse(np.array_equal(a, before))

    def test_corruption_positions_are_distinct(self):
        condition = {"blur_sigma": 1.0, "jpeg_quality": 50}
        a = preprocess(self.image, condition=condition, corruption_stage="native")
        b = preprocess(self.image, condition=condition, corruption_stage="resized")
        self.assertFalse(np.allclose(a, b))
        with self.assertRaises(ValueError):
            corrupt(self.image, jpeg_quality=0)

    def test_metrics_match_known_confusion_matrix(self):
        metrics = classification_metrics([0, 0, 1, 1], [[.9, .1], [.1, .9], [.9, .1], [.1, .9]])
        self.assertEqual([metrics[k] for k in ("tn", "fp", "fn", "tp")], [1, 1, 1, 1])
        self.assertEqual(metrics["accuracy"], .5)
        self.assertEqual(metrics["macro_f1"], .5)
        perfect = classification_metrics([0, 1], [[.9, .1], [.1, .9]])
        self.assertEqual(perfect["accuracy"], 1.)

    def test_test_samples_never_enter_train_subset(self):
        rows = [{"sample_id": f"{s}-{l}-{i}", "split": s, "label": l} for s in ("train", "val_select", "official_test") for l in (0, 1) for i in range(5)]
        sample = choose_rows(rows, "train", per_class=2)
        self.assertEqual(len(sample), 4)
        self.assertTrue(all(r["split"] == "train" for r in sample))
        self.assertEqual(sample, choose_rows(list(reversed(rows)), "train", per_class=2))

    def test_hash_leakage_is_rejected_but_internal_test_duplicates_are_retained(self):
        rows = [{"sha256": "a", "split": "train", "label": 0},
                {"sha256": "a", "split": "official_test", "label": 0}]
        with self.assertRaises(ValueError):
            audit_splits(rows)
        rows[0]["split"] = "official_test"
        self.assertEqual(audit_splits(rows)["official_test"]["REAL"], 2)

    def test_team_split_is_mapped_by_original_bytes_not_renamed_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.csv"
            with manifest.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["file", "label", "split", "sha256"])
                writer.writeheader()
                writer.writerow({"file": "cifake/val_select/REAL/renamed.jpg", "label": 0, "split": "val_select", "sha256": "a" * 64})
            mapped = map_team([{"path": "train/REAL/original.jpg", "origin": "train", "label": 0, "sha256": "a" * 64}], manifest)
            self.assertEqual(mapped[0]["path"], "train/REAL/original.jpg")
            self.assertEqual(mapped[0]["split"], "val_select")

    def test_source_byte_changes_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "a.png"
            self.image.save(image_path)
            rows = [{"path": "a.png", "sha256": file_hash(image_path)}]
            store = ImageStore(root=directory)
            audit_source(rows, store)
            image_path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                audit_source(rows, store)

    def test_pair_comparison_rejects_different_initialization(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for run in ("F04", "F05"):
                target = root / run
                target.mkdir()
                (target / "best.pdparams").write_bytes(b"test checkpoint")
                controls = {"initial_state_sha256": "same", "train": {"epochs": 1}}
                config = {"augmentation": None if run == "F04" else {"jpeg_probability": .5}}
                write_json(target / "controlled_factors.json", controls)
                write_json(target / "config.json", config)
                write_json(target / "summary.json", {"status": "completed", "checkpoint_sha256": file_hash(target / "best.pdparams"),
                    "controlled_factors_hash": object_hash(controls), "config_hash": object_hash(config)})
            verify_pair(root)
            controls["initial_state_sha256"] = "different"
            write_json(root / "F05/controlled_factors.json", controls)
            summary = {"status": "completed", "checkpoint_sha256": file_hash(root / "F05/best.pdparams"),
                       "controlled_factors_hash": object_hash(controls), "config_hash": object_hash(config)}
            write_json(root / "F05/summary.json", summary)
            with self.assertRaises(ValueError):
                verify_pair(root)

    def test_evaluation_has_one_clean_and_fixed_corruptions(self):
        recipe = {"stages": ["native", "resized"], "jpeg_qualities": [30, 75], "blur_sigmas": [.5, 2],
                  "combined": {"jpeg_quality": 50, "blur_sigma": 1}}
        result = conditions(recipe)
        self.assertEqual(len(result), 11)
        self.assertEqual(sum(c["condition"] == "clean" for c in result), 1)


if __name__ == "__main__":
    unittest.main()

