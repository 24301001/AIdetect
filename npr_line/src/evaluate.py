"""Frozen model evaluation: val_calib temperature scaling, val_policy threshold,
sealed CIFAKE official_test evaluation, MIRAGE generalization & degradation suites,
and GPU/CPU single-image latency benchmarking.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import paddle

from .common import (
    PROJECT_ROOT,
    benchmark_latency,
    compute_metrics,
    fit_temperature,
    model_size_mb,
    parameter_count,
    read_yaml,
    save_predictions_csv,
    select_policy_threshold,
    set_seed,
    setup_device,
    write_json,
)
from .data import (
    load_cifake_224_rows,
    load_cifake_raw32_rows,
    load_mirage_rows,
    make_loader,
)
from .models import build_model, describe_architecture
from .train import evaluate_loader


def evaluate_frozen_model(
    run_id: str,
    run_dir: Path,
    *,
    eval_mirage: bool = True,
    bench_latency: bool = True,
) -> dict[str, Any]:
    set_seed(42)
    device = setup_device(prefer_gpu=True)
    use_amp = device.startswith("gpu")

    cfg = read_yaml(run_dir / "config.yaml")
    ckpt_path = run_dir / "best.pdparams"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    dataset_mode = str(cfg.get("dataset", "cifake_224"))
    input_size = int(cfg.get("input_size", 224))
    eval_bs = int(cfg.get("eval_batch_size", 128))
    num_workers = int(cfg.get("num_workers", 4))

    model = build_model(
        arch=str(cfg["arch"]),
        num_classes=2,
        pretrained=False,
        npr_mode=str(cfg.get("npr_mode", "nearest")),
        stem_mode=str(cfg.get("stem_mode", "standard")),
        dropout=float(cfg.get("dropout", 0.0)),
    )
    model.set_state_dict(paddle.load(str(ckpt_path)))
    model.eval()

    print(f"\n=== Evaluating frozen model [{run_id}] ({cfg['arch']}, dataset={dataset_mode}) ===", flush=True)

    # 1. Load CIFAKE evaluation splits (val_calib, val_policy, official_test)
    if dataset_mode == "cifake_224":
        calib_rows = load_cifake_224_rows("val_calib")
        policy_rows = load_cifake_224_rows("val_policy")
        test_rows = load_cifake_224_rows("official_test")
        cache_ram = False
    elif dataset_mode == "cifake_raw32":
        calib_rows = load_cifake_raw32_rows("val_calib")
        policy_rows = load_cifake_raw32_rows("val_policy")
        test_rows = load_cifake_raw32_rows("official_test")
        cache_ram = True
    else:
        raise ValueError(f"Unknown dataset_mode: {dataset_mode}")

    def run_split(rows: list[dict[str, Any]], *, size: int | None = input_size, resize_mode: str = "center_crop_or_resize", bs: int = eval_bs, ram: bool = cache_ram):
        loader = make_loader(
            rows,
            train=False,
            batch_size=bs,
            input_size=size,
            resize_mode=resize_mode,
            augmentation="none",
            seed=42,
            num_workers=0 if (bs == 1 or ram) else num_workers,
            cache_in_ram=ram,
        )
        return evaluate_loader(model, loader, use_amp=use_amp)

    # 2. Temperature scaling on val_calib ONLY
    calib_y, calib_logits, calib_loss = run_split(calib_rows)
    calib_info = fit_temperature(calib_y, calib_logits)
    T = calib_info["temperature"]
    print(
        f"  [val_calib] T={T:.4f} | ECE: {calib_info['calib_before']['ece']:.4f} -> "
        f"{calib_info['calib_after']['ece']:.4f} | NLL: {calib_info['calib_before']['nll']:.4f} -> "
        f"{calib_info['calib_after']['nll']:.4f}",
        flush=True,
    )

    # 3. Review policy threshold tau on val_policy ONLY
    policy_y, policy_logits, _ = run_split(policy_rows)
    policy_info = select_policy_threshold(policy_y, policy_logits / T, target_accepted_acc=0.985)
    tau = policy_info["tau"]
    pt = policy_info["selected_policy_point"]
    print(
        f"  [val_policy] tau={tau:.2f} | coverage={pt['coverage']:.4f} "
        f"accepted_acc={pt['accepted_accuracy']:.4f} review_rate={pt['review_rate']:.4f}",
        flush=True,
    )

    # 4. Sealed Official Test (20,000 images)
    test_y, test_logits, test_loss = run_split(test_rows)
    test_raw_metrics = compute_metrics(test_y, test_logits)
    test_raw_metrics["loss"] = float(test_loss)
    test_cal_metrics = compute_metrics(test_y, test_logits / T)
    test_cal_metrics["temperature"] = T

    # Compute selective-decision stats on official_test using frozen tau
    test_probs_cal = np.exp(test_logits / T - np.max(test_logits / T, axis=1, keepdims=True))
    test_probs_cal /= np.sum(test_probs_cal, axis=1, keepdims=True)
    test_conf = np.max(test_probs_cal, axis=1)
    test_pred = np.argmax(test_probs_cal, axis=1)
    accept_mask = test_conf >= tau
    test_policy_stats = {
        "tau": tau,
        "coverage": float(np.mean(accept_mask)),
        "review_rate": float(1.0 - np.mean(accept_mask)),
        "accepted_accuracy": float(np.mean(test_pred[accept_mask] == test_y[accept_mask])) if np.any(accept_mask) else 1.0,
        "review_accuracy": float(np.mean(test_pred[~accept_mask] == test_y[~accept_mask])) if np.any(~accept_mask) else 1.0,
    }
    print(
        f"  [official_test] Acc={test_raw_metrics['accuracy']:.4f} Macro-F1={test_raw_metrics['macro_f1']:.4f} "
        f"AUC={test_raw_metrics['auc']:.4f} | Calib ECE={test_cal_metrics['ece']:.4f} | "
        f"AcceptAcc@tau={test_policy_stats['accepted_accuracy']:.4f} (cov={test_policy_stats['coverage']:.4f})",
        flush=True,
    )

    save_predictions_csv(
        run_dir / "official_test_predictions.csv",
        test_rows,
        test_y,
        test_logits,
        temperature=T,
    )
    np.savez_compressed(
        run_dir / "official_test_logits.npz",
        y_true=test_y,
        logits=test_logits,
        temperature=np.array([T], dtype=np.float64),
    )

    # 5. Cross-dataset & Degradation evaluation on MIRAGE
    mirage_results: dict[str, Any] = {}
    if eval_mirage:
        mirage_plan = [
            ("mirage_2200_resized", "mirage_2200", input_size, "center_crop_or_resize"),
            ("mirage_2200_native_crop", "mirage_2200", input_size, "native_crop"),
            ("mirage_224_full", "mirage_224", input_size, "center_crop_or_resize"),
            ("mirage_jpeg70", "mirage_jpeg70", input_size, "center_crop_or_resize"),
            ("mirage_blur", "mirage_blur", input_size, "center_crop_or_resize"),
        ]
        for key, subset, sz, rmode in mirage_plan:
            m_rows = load_mirage_rows(subset)
            my, mlogits, mloss = run_split(m_rows, size=sz, resize_mode=rmode, bs=eval_bs, ram=False)
            mm = compute_metrics(my, mlogits / T)
            mm["loss"] = float(mloss)
            mm["subset"] = subset
            mm["resize_mode"] = rmode
            mirage_results[key] = mm
            print(
                f"  [MIRAGE/{key}] n={mm['n']} Macro-F1={mm['macro_f1']:.4f} "
                f"AUC={mm['auc']:.4f} Acc={mm['accuracy']:.4f} "
                f"(P={mm['precision']:.4f} R={mm['recall']:.4f})",
                flush=True,
            )

    # 6. Engineering latency benchmark (GPU + CPU)
    latency_info: dict[str, Any] = {}
    if bench_latency:
        if paddle.device.is_compiled_with_cuda():
            latency_info["gpu"] = benchmark_latency(model, input_size=input_size, device="gpu:0", warmup=15, runs=60)
        latency_info["cpu"] = benchmark_latency(model, input_size=input_size, device="cpu", warmup=5, runs=30)
        print(
            f"  [Latency] GPU P50={latency_info.get('gpu', {}).get('latency_ms_p50', float('nan')):.2f} ms | "
            f"CPU P50={latency_info['cpu']['latency_ms_p50']:.2f} ms",
            flush=True,
        )

    report = {
        "run_id": run_id,
        "config": cfg,
        "architecture": describe_architecture(model),
        "parameters": parameter_count(model),
        "model_size_mb_fp32": round(model_size_mb(model), 4),
        "calibration_val_calib": calib_info,
        "policy_val_policy": policy_info,
        "official_test_raw": test_raw_metrics,
        "official_test_calibrated": test_cal_metrics,
        "official_test_policy": test_policy_stats,
        "mirage": mirage_results,
        "latency": latency_info,
    }
    write_json(PROJECT_ROOT / "results" / f"eval_{run_id}.json", report)
    write_json(run_dir / "eval_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a frozen NPR checkpoint.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--skip-mirage", action="store_true")
    parser.add_argument("--skip-latency", action="store_true")
    args = parser.parse_args()
    run_dir = Path(args.run_dir) if args.run_dir else (PROJECT_ROOT / "experiments" / args.run_id)
    evaluate_frozen_model(
        args.run_id,
        run_dir,
        eval_mirage=not args.skip_mirage,
        bench_latency=not args.skip_latency,
    )


if __name__ == "__main__":
    main()
