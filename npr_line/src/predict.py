"""Unified single-image inference entrypoint for TinyJudge NPR models (Gradio-compatible)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import paddle
from PIL import Image

from .common import MEAN, PROJECT_ROOT, STD, read_json, read_yaml, setup_device, softmax_np
from .models import build_model


def predict(
    image_path: str | Path,
    checkpoint: str | Path,
    config_path: str | Path | None = None,
    *,
    temperature: float | None = None,
    review_tau: float | None = None,
    threshold: float = 0.5,
    prefer_gpu: bool = True,
) -> dict[str, Any]:
    """Run calibrated single-image inference returning the TinyJudge contract dict."""
    ckpt = Path(checkpoint)
    if not ckpt.is_file():
        raise FileNotFoundError(f"NPR checkpoint not found: {ckpt}")

    cfg_path = Path(config_path) if config_path else (ckpt.parent / "config.yaml")
    cfg = read_yaml(cfg_path)

    # Auto-load calibrated T and review tau from eval_report.json if available
    eval_json = ckpt.parent / "eval_report.json"
    if eval_json.is_file():
        rep = read_json(eval_json)
        if temperature is None:
            temperature = float(rep["calibration_val_calib"]["temperature"])
        if review_tau is None:
            review_tau = float(rep["policy_val_policy"]["tau"])

    T = float(temperature) if temperature is not None else 1.0
    tau = float(review_tau) if review_tau is not None else 0.70

    device = setup_device(prefer_gpu=prefer_gpu)
    model = build_model(
        arch=str(cfg.get("arch", "npr_resnet50")),
        num_classes=2,
        pretrained=False,
        npr_mode=str(cfg.get("npr_mode", "nearest")),
        stem_mode=str(cfg.get("stem_mode", "standard")),
        dropout=float(cfg.get("dropout", 0.0)),
    )
    model.set_state_dict(paddle.load(str(ckpt)))
    model.eval()

    input_size = int(cfg.get("input_size", 224))
    t0 = time.perf_counter()
    with Image.open(image_path) as im:
        orig_w, orig_h = im.size
        im_rgb = im.convert("RGB")
        if orig_w != input_size or orig_h != input_size:
            im_rgb = im_rgb.resize((input_size, input_size), Image.Resampling.BICUBIC)
        arr = np.asarray(im_rgb, dtype=np.float32) / 255.0

    arr = (arr - MEAN) / STD
    arr = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)

    with paddle.no_grad():
        logits = model(paddle.to_tensor(arr)).numpy()
        if device.startswith("gpu"):
            paddle.device.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    raw_prob = softmax_np(logits)[0]
    cal_prob = softmax_np(logits / T)[0]
    p_fake = float(cal_prob[1])
    confidence = float(max(p_fake, 1.0 - p_fake))
    label = "FAKE" if p_fake >= threshold else "REAL"
    action = "ACCEPT" if confidence >= tau else "REVIEW"

    warning = ""
    if orig_w > 512 or orig_h > 512:
        warning = "OOD notice: high-resolution real-world image resized to model input; treat result with caution."

    return {
        "model_id": cfg.get("run_id", cfg.get("arch")),
        "arch": cfg.get("arch"),
        "label": label,
        "p_fake_raw": float(raw_prob[1]),
        "p_fake": p_fake,
        "confidence": confidence,
        "action": action,
        "temperature": T,
        "review_tau": tau,
        "threshold": float(threshold),
        "input_size": input_size,
        "device": device,
        "latency_ms": round(latency_ms, 2),
        "warning": warning,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="TinyJudge NPR single-image prediction.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", default=str(PROJECT_ROOT / "experiments" / "F_NPR_Best" / "best.pdparams"))
    parser.add_argument("--config", default=None)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    res = predict(args.image, args.checkpoint, args.config, prefer_gpu=not args.cpu)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
