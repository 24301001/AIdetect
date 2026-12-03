"""Unit tests for TinyJudge NPR models, operators, calibration, and unified contracts."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import paddle
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import compute_metrics, fit_temperature, select_policy_threshold, write_yaml
from src.models import VALID_ARCHS, build_model, describe_architecture
from src.npr_ops import ECABlock, HighFreqGatedSkip, MultiScaleNPR, SingleScaleNPR
from src.predict import predict


def test_all_archs_standard_and_odd_sizes() -> None:
    x_even = paddle.randn([2, 3, 224, 224], dtype="float32")
    x_odd = paddle.randn([2, 3, 223, 225], dtype="float32")
    for arch in VALID_ARCHS:
        model = build_model(arch=arch, num_classes=2, pretrained=False)
        model.train()
        out = model(x_even)
        assert list(out.shape) == [2, 2], f"{arch} bad shape: {out.shape}"
        loss = out.mean()
        loss.backward()
        grad_ok = any(p.grad is not None and float(paddle.abs(p.grad).sum().item()) > 0 for p in model.parameters())
        assert grad_ok, f"{arch} received zero gradients"

        model.eval()
        with paddle.no_grad():
            out_odd, emb = model(x_odd, return_features=True)
        assert list(out_odd.shape) == [2, 2], f"{arch} odd shape fail: {out_odd.shape}"
        assert list(emb.shape) == [2, 512], f"{arch} emb shape fail: {emb.shape}"
        info = describe_architecture(model)
        assert 1_300_000 < info["total_params"] < 1_700_000, f"Unexpected param count: {info}"
        print(f"  [PASS] {arch}: params={info['total_params']:,} ({info['fp32_size_mb']:.2f} MB)")


def test_native32_stem_and_npr_modes() -> None:
    x32 = paddle.randn([4, 3, 32, 32], dtype="float32")
    for mode in ("nearest", "bilinear"):
        m1 = build_model(arch="npr_resnet50", pretrained=False, npr_mode=mode, stem_mode="native32")
        out = m1(x32)
        assert list(out.shape) == [4, 2]
    m3 = build_model(arch="ms_npr_eca_resnet50", pretrained=False, stem_mode="native32")
    out3 = m3(x32)
    assert list(out3.shape) == [4, 2]
    print("  [PASS] native32 stem & nearest/bilinear NPR modes")


def test_npr_ops_zero_for_constant_image() -> None:
    const = paddle.ones([2, 3, 32, 32], dtype="float32") * 0.42
    for mode in ("nearest", "bilinear"):
        op = SingleScaleNPR(mode=mode, scale=2)
        res = op(const)
        assert float(paddle.abs(res).max().item()) < 1e-6
    print("  [PASS] SingleScaleNPR zero residual on constant image")


def test_calibration_policy_and_predict_contract() -> None:
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, size=500)
    logits = np.zeros((500, 2), dtype=np.float64)
    logits[y == 0, 0] = 3.0 + rng.normal(0, 1.0, size=(y == 0).sum())
    logits[y == 1, 1] = 3.0 + rng.normal(0, 1.0, size=(y == 1).sum())

    m = compute_metrics(y, logits)
    assert m["accuracy"] > 0.85 and m["macro_f1"] > 0.85
    cal = fit_temperature(y, logits)
    assert 0.05 <= cal["temperature"] <= 20.0
    pol = select_policy_threshold(y, logits / cal["temperature"])
    assert 0.50 <= pol["tau"] <= 0.99

    # End-to-end predict() smoke with temp checkpoint and image
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        model = build_model("ms_npr_eca_resnet50", pretrained=False)
        ckpt = tmp_dir / "best.pdparams"
        paddle.save(model.state_dict(), str(ckpt))
        cfg = {"run_id": "test_npr", "arch": "ms_npr_eca_resnet50", "npr_mode": "nearest", "stem_mode": "standard", "input_size": 224}
        write_yaml(tmp_dir / "config.yaml", cfg)
        img_path = tmp_dir / "dummy.png"
        Image.fromarray(rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)).save(img_path)

        res = predict(img_path, ckpt, prefer_gpu=False)
        assert res["label"] in ("REAL", "FAKE")
        assert 0.0 <= res["p_fake"] <= 1.0
        assert res["action"] in ("ACCEPT", "REVIEW")
    print("  [PASS] calibration, risk-coverage policy, and predict() contract")


if __name__ == "__main__":
    print("Running TinyJudge NPR unit tests...")
    test_all_archs_standard_and_odd_sizes()
    test_native32_stem_and_npr_modes()
    test_npr_ops_zero_for_constant_image()
    test_calibration_policy_and_predict_contract()
    print("ALL NPR UNIT TESTS PASSED!")
