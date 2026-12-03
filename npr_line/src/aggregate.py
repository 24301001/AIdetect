"""Aggregate HPO/ablation summaries into CSVs and auto-build final full-train configs."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from .common import PROJECT_ROOT, read_json, write_json, write_yaml

HPO_IDS = [f"N{i:02d}" for i in range(13)]
FINAL_IDS = ["F_NPR_Base", "F_NPR_Best", "F_NPR_Robust", "F_NPR_Raw32"]


def aggregate_hpo() -> dict[str, Any]:
    rows = []
    for rid in HPO_IDS:
        sp = PROJECT_ROOT / "experiments" / rid / "summary.json"
        if not sp.is_file():
            continue
        s = read_json(sp)
        cfg = s["config"]
        bv = s["best_val_select"]
        rows.append(
            {
                "run_id": rid,
                "variable": s.get("variable", cfg.get("variable", "")),
                "arch": cfg["arch"],
                "npr_mode": cfg.get("npr_mode", "nearest"),
                "optimizer": cfg["optimizer"],
                "lr": cfg["lr"],
                "batch_size": cfg["batch_size"],
                "weight_decay": cfg["weight_decay"],
                "label_smoothing": cfg.get("label_smoothing", 0.0),
                "scheduler": cfg.get("scheduler", "cosine"),
                "augmentation": cfg.get("augmentation", "basic"),
                "val_acc": round(bv["accuracy"], 6),
                "val_precision": round(bv["precision"], 6),
                "val_recall": round(bv["recall"], 6),
                "val_f1": round(bv["f1"], 6),
                "val_macro_f1": round(bv["macro_f1"], 6),
                "val_auc": round(bv["auc"], 6),
                "val_ece": round(bv["ece"], 6),
                "best_epoch": s["best_epoch"],
                "train_seconds": s["train_seconds"],
                "parameters": s["parameters"],
                "model_size_mb": s["model_size_mb_fp32"],
            }
        )

    if not rows:
        raise RuntimeError("No N00-N12 summary.json files found to aggregate.")

    out_csv = PROJECT_ROOT / "results" / "hpo_npr.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Select best pure hyperparameter recipe among N00-N07 (same Arch-1 + basic aug)
    hpo_candidates = [r for r in rows if r["run_id"] in {f"N{i:02d}" for i in range(8)}]
    best_hpo = max(hpo_candidates, key=lambda r: (r["val_macro_f1"], r["val_auc"]))

    # Select best improved architecture between N11 (MS-NPR) and N12 (MS-NPR-ECA)
    arch_candidates = [r for r in rows if r["run_id"] in {"N11", "N12"}]
    best_improved = max(arch_candidates, key=lambda r: (r["val_macro_f1"], r["val_auc"])) if arch_candidates else best_hpo

    # Save controlled architecture ablation table (N10, N00, N11, N12)
    ablation_order = ["N10", "N00", "N08", "N11", "N12", "N09"]
    ablation_rows = [r for rid in ablation_order for r in rows if r["run_id"] == rid]
    with (PROJECT_ROOT / "results" / "ablation_npr.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(ablation_rows)

    # Build final full-training configs using best HPO recipe
    best_hpo_cfg = read_json(PROJECT_ROOT / "experiments" / best_hpo["run_id"] / "summary.json")["config"]
    base_full = {
        "dataset": "cifake_224",
        "input_size": 224,
        "stem_mode": "standard",
        "pretrained": True,
        "train_per_class": None,  # full 78,961 train split
        "val_per_class": None,    # full 9,870 val_select split
        "epochs": 12,
        "patience": 4,
        "batch_size": best_hpo_cfg["batch_size"],
        "eval_batch_size": 128,
        "optimizer": best_hpo_cfg["optimizer"],
        "lr": best_hpo_cfg["lr"],
        "weight_decay": best_hpo_cfg["weight_decay"],
        "label_smoothing": best_hpo_cfg.get("label_smoothing", 0.0),
        "scheduler": best_hpo_cfg.get("scheduler", "cosine"),
        "momentum": best_hpo_cfg.get("momentum", 0.9),
        "class_weight": True,
        "use_amp": True,
        "num_workers": 4,
        "seed": 42,
    }

    final_configs = {
        "F_NPR_Base": {
            **base_full,
            "run_id": "F_NPR_Base",
            "variable": f"Full CIFAKE-224 canonical NPR-ResNet50 (recipe from {best_hpo['run_id']})",
            "arch": "npr_resnet50",
            "npr_mode": "nearest",
            "augmentation": "basic",
        },
        "F_NPR_Best": {
            **base_full,
            "run_id": "F_NPR_Best",
            "variable": f"Full CIFAKE-224 improved {best_improved['arch']} (recipe from {best_hpo['run_id']})",
            "arch": best_improved["arch"],
            "npr_mode": "nearest",
            "augmentation": "basic",
        },
        "F_NPR_Robust": {
            **base_full,
            "run_id": "F_NPR_Robust",
            "variable": f"Full CIFAKE-224 improved {best_improved['arch']} + online JPEG/Blur aug",
            "arch": best_improved["arch"],
            "npr_mode": "nearest",
            "augmentation": "jpeg_blur",
            "aug_prob": 0.35,
        },
        "F_NPR_Raw32": {
            **base_full,
            "run_id": "F_NPR_Raw32",
            "variable": f"Full native 32x32 CIFAKE_raw {best_improved['arch']} (no 8x bicubic upsampling)",
            "dataset": "cifake_raw32",
            "input_size": 32,
            "stem_mode": "native32",
            "arch": best_improved["arch"],
            "npr_mode": "nearest",
            "augmentation": "basic",
            "epochs": 15,
            "patience": 5,
            "batch_size": 128,
            "eval_batch_size": 256,
            "num_workers": 0,
        },
    }

    for fid, fcfg in final_configs.items():
        write_yaml(PROJECT_ROOT / "configs" / f"{fid}.yaml", fcfg)

    selection = {
        "best_hpo_run": best_hpo,
        "best_improved_arch_run": best_improved,
        "generated_final_configs": list(final_configs.keys()),
    }
    write_json(PROJECT_ROOT / "results" / "hpo_selection.json", selection)
    print(f"Aggregated {len(rows)} HPO runs -> {out_csv}")
    print(f"Best HPO recipe: {best_hpo['run_id']} (val_macro_f1={best_hpo['val_macro_f1']:.4f})")
    print(f"Best improved arch: {best_improved['run_id']} ({best_improved['arch']}, val_macro_f1={best_improved['val_macro_f1']:.4f})")
    return selection


def aggregate_final_evals() -> None:
    final_rows = []
    mirage_rows = []
    for fid in FINAL_IDS:
        ep = PROJECT_ROOT / "results" / f"eval_{fid}.json"
        if not ep.is_file():
            continue
        r = read_json(ep)
        tr = r["official_test_raw"]
        tc = r["official_test_calibrated"]
        tp = r["official_test_policy"]
        cal = r["calibration_val_calib"]
        lat = r.get("latency", {})

        final_rows.append(
            {
                "run_id": fid,
                "arch": r["config"]["arch"],
                "dataset": r["config"]["dataset"],
                "input_size": r["config"]["input_size"],
                "augmentation": r["config"]["augmentation"],
                "parameters": r["parameters"],
                "model_size_mb": r["model_size_mb_fp32"],
                "test_acc": round(tr["accuracy"], 6),
                "test_precision": round(tr["precision"], 6),
                "test_recall": round(tr["recall"], 6),
                "test_f1": round(tr["f1"], 6),
                "test_macro_f1": round(tr["macro_f1"], 6),
                "test_auc": round(tr["auc"], 6),
                "tn": tr["tn"],
                "fp": tr["fp"],
                "fn": tr["fn"],
                "tp": tr["tp"],
                "ece_before": round(tr["ece"], 6),
                "ece_after": round(tc["ece"], 6),
                "nll_before": round(tr["nll"], 6),
                "nll_after": round(tc["nll"], 6),
                "temperature_T": round(cal["temperature"], 4),
                "review_tau": round(tp["tau"], 4),
                "accept_coverage": round(tp["coverage"], 4),
                "accepted_acc": round(tp["accepted_accuracy"], 6),
                "gpu_p50_ms": round(lat.get("gpu", {}).get("latency_ms_p50", float("nan")), 3),
                "cpu_p50_ms": round(lat.get("cpu", {}).get("latency_ms_p50", float("nan")), 3),
            }
        )

        for mkey, mm in r.get("mirage", {}).items():
            mirage_rows.append(
                {
                    "run_id": fid,
                    "arch": r["config"]["arch"],
                    "augmentation": r["config"]["augmentation"],
                    "mirage_suite": mkey,
                    "n": mm["n"],
                    "macro_f1": round(mm["macro_f1"], 6),
                    "auc": round(mm["auc"], 6),
                    "accuracy": round(mm["accuracy"], 6),
                    "precision": round(mm["precision"], 6),
                    "recall": round(mm["recall"], 6),
                    "f1_fake": round(mm["f1"], 6),
                }
            )

    if final_rows:
        out_f = PROJECT_ROOT / "results" / "final_models_summary.csv"
        with out_f.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(final_rows[0].keys()))
            writer.writeheader()
            writer.writerows(final_rows)
        print(f"Saved {out_f}")

    if mirage_rows:
        out_m = PROJECT_ROOT / "results" / "mirage_generalization.csv"
        with out_m.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(mirage_rows[0].keys()))
            writer.writeheader()
            writer.writerows(mirage_rows)
        print(f"Saved {out_m}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["hpo", "final", "all"], default="all")
    args = parser.parse_args()
    if args.stage in ("hpo", "all"):
        aggregate_hpo()
    if args.stage in ("final", "all"):
        aggregate_final_evals()


if __name__ == "__main__":
    main()
