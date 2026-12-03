"""TinyJudge C 任务 D1-D2 冒烟：前向 + 1 epoch + checkpoint 恢复。

用法（项目根目录）：
    python src/train/smoke_test.py              # 跑全部三个模型
    python src/train/smoke_test.py F02          # 只跑指定模型（F02/F01_VGG11/F01）
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paddle
from paddle.io import DataLoader

from models.classic import build_model, count_params
from train import Trainer, MockDataset, save_checkpoint, load_checkpoint


def smoke_one_model(model_id, lr=3e-4, batch_size=32):
    print(f"\n=== Smoke test: {model_id} ===")
    t0 = time.time()
    model = build_model(model_id, num_classes=2)

    # 1) 前向测试
    x = paddle.randn([4, 3, 224, 224])
    logits = model(x)
    assert list(logits.shape) == [4, 2], f"Unexpected logits shape: {logits.shape}"
    print(f"Forward OK: {logits.shape}")

    # 2) 参数量（network_table 素材）
    print(f"Parameters: {count_params(model):,}")

    # 3) 1 epoch 训练（Mock 数据，32 张 224x224，1 个 batch）
    dataset = MockDataset(num_samples=batch_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = paddle.optimizer.AdamW(
        learning_rate=lr, parameters=model.parameters()
    )
    trainer = Trainer(
        model, optimizer, paddle.nn.CrossEntropyLoss(), device="cpu"
    )
    metrics = trainer.train_one_epoch(loader, log_prefix=f"[{model_id}]")
    print(f"1 epoch metrics: {metrics}")

    # 4) 保存与恢复
    ckpt_path = os.path.join(os.path.dirname(__file__), f"smoke_{model_id}.pdparams")
    save_checkpoint(model, optimizer, epoch=1, metrics=metrics, path=ckpt_path)
    model2 = build_model(model_id, num_classes=2)
    opt2 = paddle.optimizer.AdamW(learning_rate=lr, parameters=model2.parameters())
    epoch, loaded = load_checkpoint(model2, opt2, ckpt_path)
    assert epoch == 1, f"epoch mismatch: {epoch}"
    assert loaded == metrics, f"metrics mismatch: {loaded} vs {metrics}"
    print(f"Checkpoint OK: epoch={epoch}, metrics={loaded}")
    os.remove(ckpt_path)  # 冒烟测试不留垃圾

    print(f"({model_id} total: {time.time() - t0:.1f}s)")


def main():
    # 命令行可指定单个模型；默认由小到大全部跑
    targets = sys.argv[1:] or ["F02", "F01_VGG11", "F01"]
    for model_id in targets:
        smoke_one_model(model_id)
    if len(targets) == 3:
        print("\n=== ALL SMOKE TESTS PASSED ===")
    else:
        print(f"\n=== {targets[0]} SMOKE TEST PASSED ===")


if __name__ == "__main__":
    main()
