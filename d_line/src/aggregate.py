"""Collect M00-M11 summaries into results/hpo.csv and choose the F03 recipe."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .common import EXPERIMENTS_DIR, RESULTS_DIR, read_yaml, write_yaml

RUN_IDS = [f"M{i:02d}" for i in range(12)]


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for rid in RUN_IDS:
        summary_path = EXPERIMENTS_DIR / rid / "summary.json"
        if not summary_path.exists():
            print(f"skip missing {rid}")
            continue
        s = json.loads(summary_path.read_text(encoding="utf-8"))
        cfg = s["config"]
        val = s["best_val"]
        rows.append(
            {
                "run_id": rid,
                "variable": cfg.get("note", ""),
                "optimizer": cfg["optimizer"],
                "lr": cfg["lr"],
                "batch_size": cfg["batch_size"],
                "weight_decay": cfg["weight_decay"],
                "label_smoothing": cfg.get("label_smoothing", 0.0),
                "scheduler": cfg.get("scheduler", "constant"),
                "augmentation": cfg.get("augmentation", "basic"),
                "val_acc": val["accuracy"],
                "val_precision": val["precision"],
                "val_recall": val["recall"],
                "val_f1": val["f1"],
                "val_auc": val["auc"],
                "best_epoch": s["best_epoch"],
                "train_seconds": s["train_seconds"],
                "parameters": s["parameters"],
                "model_size_mb": s["parameter_size_mb_fp32"],
            }
        )

    out = RESULTS_DIR / "hpo.csv"
    if rows:
        with out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {out} ({len(rows)} runs)")

        best = max(rows, key=lambda r: (float(r["val_f1"]), float(r["val_acc"])))
        print("best by val_f1:", best["run_id"], best["val_f1"], best["val_acc"])
        best_cfg = read_yaml(EXPERIMENTS_DIR / best["run_id"] / "config.yaml")
        f03 = dict(best_cfg)
        f03.update(
            {
                "run_id": "F03",
                "epochs": 4,
                "train_per_class": 3000,
                "val_per_class": 800,
                "batch_size": int(best_cfg["batch_size"]),
                "note": f"final lightweight model using {best['run_id']} recipe; CPU reduced-budget",
            }
        )
        write_yaml("configs/F03.yaml", f03)
        print("wrote configs/F03.yaml from", best["run_id"])
    else:
        print("no summaries found")


if __name__ == "__main__":
    main()
