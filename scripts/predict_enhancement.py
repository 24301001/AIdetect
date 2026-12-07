"""Offline single-image inference for the team's demo integration."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    import paddle
    from PIL import Image
    from src.augmentation import preprocess
    from src.models import build_model
    from src.experiment_io import file_hash
    root = Path(args.run_dir)
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if summary["status"] != "completed" or file_hash(root / "best.pdparams") != summary["checkpoint_sha256"]:
        raise ValueError("missing, incomplete or changed checkpoint")
    paddle.set_device(args.device)
    model = build_model(pretrained=False)
    model.set_state_dict(paddle.load(str(root / "best.pdparams")))
    model.eval()
    with Image.open(args.image) as image:
        x = preprocess(image, config["data"]["resize_short"], config["data"]["crop_size"])
    with paddle.no_grad():
        probability = paddle.nn.functional.softmax(model(paddle.to_tensor(x[None])), axis=1).numpy()[0]
    print(json.dumps({"label": "FAKE" if probability[1] > probability[0] else "REAL",
        "p_fake": float(probability[1]), "confidence": float(probability.max()),
        "scope": summary["scope"], "calibrated": False, "device": paddle.get_device()}, indent=2))


if __name__ == "__main__":
    main()

