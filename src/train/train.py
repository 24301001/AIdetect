"""TinyJudge C 任务：通用训练框架。

Trainer:
- train_one_epoch / evaluate：D1-D2 冒烟用的基础接口
- predict：收集 y_true / p_fake，供统一评估（src/eval）使用
- fit：完整训练循环——每 epoch 记录 history、val 上选优、保存 best checkpoint
"""
import csv
import os
import time

import numpy as np
import paddle
from paddle.io import Dataset


class MockDataset(Dataset):
    """随机张量数据集，仅用于冒烟测试，不接触真实图像。"""

    def __init__(self, num_samples=512, image_size=224, num_classes=2, seed=42):
        rng = np.random.default_rng(seed)
        self.images = rng.random(
            (num_samples, 3, image_size, image_size), dtype=np.float32
        )
        self.labels = rng.integers(0, num_classes, size=num_samples, dtype=np.int64)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]


class Trainer:
    def __init__(self, model, optimizer, loss_fn, device="cpu"):
        paddle.set_device(device)
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn

    def train_one_epoch(self, dataloader, log_prefix="", log_every=0):
        self.model.train()
        total_loss, correct, total = 0.0, 0, 0
        n_steps = len(dataloader)
        for step, (images, labels) in enumerate(dataloader):
            logits = self.model(images)
            loss = self.loss_fn(logits, labels)
            loss.backward()
            self.optimizer.step()
            self.optimizer.clear_grad()

            total_loss += float(loss)
            correct += int((paddle.argmax(logits, axis=1) == labels).numpy().sum())
            total += labels.shape[0]
            if log_every and (step + 1) % log_every == 0:
                acc = correct / max(total, 1)
                print(
                    f"{log_prefix}  batch {step + 1}/{n_steps}: "
                    f"loss={float(loss):.4f} run_acc={acc:.4f}",
                    flush=True,
                )
        return {
            "loss": total_loss / n_steps,
            "acc": correct / max(total, 1),
        }

    @paddle.no_grad()
    def predict(self, dataloader, loss_fn=None):
        """前向收集标签与 P(FAKE)，返回 (y_true, y_prob, avg_loss)。"""
        self.model.eval()
        y_true_all, y_prob_all = [], []
        total_loss, n_batches = 0.0, 0
        for images, labels in dataloader:
            logits = self.model(images)
            if loss_fn is not None:
                total_loss += float(loss_fn(logits, labels))
                n_batches += 1
            probs = paddle.nn.functional.softmax(logits, axis=1).numpy()
            y_true_all.append(labels.numpy())
            y_prob_all.append(probs[:, 1])
        y_true = np.concatenate(y_true_all)
        y_prob = np.concatenate(y_prob_all)
        avg_loss = total_loss / n_batches if n_batches else float("nan")
        return y_true, y_prob, avg_loss

    @paddle.no_grad()
    def evaluate(self, dataloader):
        y_true, y_prob, _ = self.predict(dataloader)
        correct = int(((y_prob >= 0.5).astype(int) == y_true).sum())
        return {"acc": correct / max(len(y_true), 1)}

    def fit(
        self,
        train_loader,
        val_loader=None,
        epochs=4,
        out_dir=None,
        ckpt_path=None,
        log_prefix="",
        log_every=0,
        seed=42,
    ):
        """完整训练循环。

        - 每个 epoch 结束后在 val_loader 上评估（acc + loss）
        - val_acc 最优的 epoch 保存 best checkpoint
        - 输出 result/history.csv 和 figures/results.png（有 matplotlib 时）
        Returns:
            (history: list[dict], best: dict(epoch, val_acc, val_loss))
        """
        from .plots import plot_history
        from .checkpoint import save_checkpoint

        result_dir = None
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            result_dir = os.path.join(out_dir, "result")
            os.makedirs(result_dir, exist_ok=True)
        history = []
        best = {"epoch": -1, "val_acc": -1.0, "val_loss": float("inf")}

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            train_metrics = self.train_one_epoch(
                train_loader, log_prefix=f"{log_prefix} [epoch {epoch}/{epochs}]",
                log_every=log_every,
            )
            val_metrics = {"loss": None, "acc": None, "f1": None}
            if val_loader is not None:
                y_true, y_prob, val_loss = self.predict(val_loader, self.loss_fn)
                val_metrics["loss"] = val_loss
                val_metrics["acc"] = float(
                    ((y_prob >= 0.5).astype(int) == y_true).mean()
                )
                tp = int(((y_true == 1) & (y_prob >= 0.5)).sum())
                fp = int(((y_true == 0) & (y_prob >= 0.5)).sum())
                fn = int(((y_true == 1) & (y_prob < 0.5)).sum())
                precision = tp / max(tp + fp, 1)
                recall = tp / max(tp + fn, 1)
                val_metrics["f1"] = 2 * precision * recall / max(precision + recall, 1e-12)

                if val_metrics["acc"] > best["val_acc"]:
                    best = {
                        "epoch": epoch,
                        "val_acc": val_metrics["acc"],
                        "val_loss": val_loss,
                    }
                    if ckpt_path:
                        save_checkpoint(
                            self.model, self.optimizer, epoch, val_metrics, ckpt_path
                        )

            row = {
                "epoch": epoch,
                "train_loss": round(train_metrics["loss"], 6),
                "train_acc": round(train_metrics["acc"], 6),
                "val_loss": (
                    round(val_metrics["loss"], 6) if val_metrics["loss"] is not None else ""
                ),
                "val_acc": (
                    round(val_metrics["acc"], 6) if val_metrics["acc"] is not None else ""
                ),
                "val_f1": (
                    round(val_metrics["f1"], 6) if val_metrics["f1"] is not None else ""
                ),
                "lr": float(self.optimizer.get_lr()),
                "time_sec": round(time.time() - t0, 1),
            }
            history.append(row)
            print(
                f"{log_prefix} epoch {epoch}/{epochs}: "
                f"train_loss={row['train_loss']:.4f} train_acc={row['train_acc']:.4f} "
                f"val_loss={row['val_loss']} val_acc={row['val_acc']} "
                f"({row['time_sec']}s)",
                flush=True,
            )

            if out_dir:
                with open(os.path.join(result_dir, "history.csv"), "w", newline="",
                          encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                    writer.writerows(history)
                plot_history(history, out_dir)

        print(
            f"{log_prefix} best: epoch={best['epoch']} "
            f"val_acc={best['val_acc']:.4f}" if best["epoch"] > 0 else
            f"{log_prefix} no validation set used"
        )
        return history, best
