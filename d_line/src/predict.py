"""Single-image inference entry point for F03 (PaddlePaddle)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import MEAN, STD, read_yaml
from .model import build_model

import numpy as np
import paddle
from PIL import Image


def predict(image_path: str | Path, checkpoint: str | Path, input_size: int = 160, threshold: float = 0.5) -> dict:
    model = build_model(num_classes=2, pretrained=False)
    model.set_state_dict(paddle.load(str(checkpoint)))
    model.eval()

    with Image.open(image_path) as im:
        im = im.convert("RGB").resize((input_size, input_size), Image.Resampling.BICUBIC)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    arr = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)

    with paddle.no_grad():
        logits = model(paddle.to_tensor(arr))
        prob = paddle.nn.functional.softmax(logits, axis=1).numpy()[0]
    p_fake = float(prob[1])
    label = "FAKE" if p_fake >= threshold else "REAL"
    action = "REVIEW" if abs(p_fake - 0.5) < 0.15 else "ACCEPT"
    return {
        "label": label,
        "p_fake": p_fake,
        "confidence": max(p_fake, 1.0 - p_fake),
        "action": action,
        "threshold": float(threshold),
        "input_size": int(input_size),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", default="experiments/F03/best.pdparams")
    parser.add_argument("--config", default="experiments/F03/config.yaml")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    cfg = read_yaml(args.config)
    result = predict(args.image, args.checkpoint, int(cfg.get("input_size", 160)), args.threshold)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
