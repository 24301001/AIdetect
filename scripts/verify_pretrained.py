"""Day-1 deliverable: strict public pretrained load, forward/backward and seed check."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="artifacts/pretrained/ResNet50_vd_pretrained.pdparams")
    parser.add_argument("--device", default="gpu:0")
    parser.add_argument("--output", default="artifacts/pretrained/load_check.json")
    args = parser.parse_args()
    import numpy as np
    import paddle
    from src.train.enhancement import seed_everything, state_hash, environment
    from src.models import build_model
    from src.experiment_io import file_hash, write_json
    paddle.set_device(args.device)
    seed_everything(42)
    model = build_model(pretrained=args.weights)
    initial = state_hash(model)
    structure = {"model_id": "ResNet50_vd", "output_classes": 2,
        "parameter_count": sum(int(np.prod(p.shape)) for p in model.parameters()),
        "conv2d_count_including_projection": sum(isinstance(layer, paddle.nn.Conv2D) for layer in model.sublayers()),
        "linear_count": sum(isinstance(layer, paddle.nn.Linear) for layer in model.sublayers()),
        "bottleneck_blocks": 16, "stage_depths": [3, 4, 6, 3]}
    write_json(Path(args.output).parent / "network_structure.json", structure)
    (Path(args.output).parent / "network_structure.txt").write_text(str(model), encoding="utf-8")
    model.train()
    x = paddle.to_tensor(np.random.RandomState(42).normal(size=(2, 3, 224, 224)).astype("float32"))
    y = paddle.to_tensor([0, 1], dtype="int64")
    logits = model(x)
    assert list(logits.shape) == [2, 2]
    loss = paddle.nn.functional.cross_entropy(logits, y)
    loss.backward()
    assert model.fc.weight.grad is not None and bool(paddle.isfinite(model.fc.weight.grad).all().item())
    first_report = model.pretrained_report
    del model
    seed_everything(42)
    second = build_model(pretrained=args.weights)
    assert state_hash(second) == initial, "same seed/pretrain must reproduce the two-class initialization"
    report = {"status": "passed", "pretrained_sha256": file_hash(args.weights),
        "initial_state_sha256": initial, "output_shape": list(logits.shape),
        "finite_backward": True, "same_seed_same_initialization": True,
        "loss_on_random_tensor": float(loss.item()), "load_report": first_report,
        "environment": environment(), "note": "This is a load/gradient smoke test, not a trained model or accuracy result."}
    write_json(args.output, report)
    print(report)


if __name__ == "__main__":
    main()

