# D 线调参分析（MobileNetV3-Small）

> 本文件由 `src/report.py` 根据 `results/hpo.csv` 和 `experiments/F03/summary.json` 自动生成。

## 1. 实验口径

- 模型：PaddlePaddle `paddle.vision.models.mobilenet_v3_small`，ImageNet 预训练，2 类输出。
- 数据：CIFAKE 224，`train` 固定平衡子集 2,000 张（每类 1,000），`val_select` 固定平衡子集 800 张（每类 400）。
- 输入：160×160；缓存 176×176 后随机裁到 160（CPU 复现预算所限，官方配置为 224）。
- 选优：只看 `val_select` 的 F1/Accuracy；未使用 `val_calib`、`val_policy`、`official_test`。
- 每个 run 独立初始化、独立训练，不从上一组实验续训。

## 2. 12 组结果

| Run | 变量 | Optimizer | LR | Batch | WD | LS | Scheduler | Aug | Val Acc | Val F1 | Val AUC |
|---|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|
| M00 | baseline | AdamW | 0.0003 | 32 | 0.0001 | 0.0 | constant | basic | 83.38% | 81.66% | 93.34% |
| M01 | lower learning rate | AdamW | 0.0001 | 32 | 0.0001 | 0.0 | constant | basic | 81.12% | 82.90% | 90.84% |
| M02 | higher learning rate | AdamW | 0.001 | 32 | 0.0001 | 0.0 | constant | basic | 85.38% | 84.54% | 93.18% |
| M03 | Adam optimizer | Adam | 0.0003 | 32 | 0.0001 | 0.0 | constant | basic | 85.25% | 83.88% | 94.13% |
| M04 | SGD + momentum 0.9 | SGD | 0.0003 | 32 | 0.0001 | 0.0 | constant | basic | 66.38% | 68.76% | 73.37% |
| M05 | no weight decay | AdamW | 0.0003 | 32 | 0.0 | 0.0 | constant | basic | 84.25% | 83.33% | 93.64% |
| M06 | stronger weight decay | AdamW | 0.0003 | 32 | 0.01 | 0.0 | constant | basic | 83.00% | 81.27% | 93.46% |
| M07 | smaller batch | AdamW | 0.0003 | 16 | 0.0001 | 0.0 | constant | basic | 89.12% | 89.19% | 95.50% |
| M08 | larger batch | AdamW | 0.0003 | 64 | 0.0001 | 0.0 | constant | basic | 79.50% | 81.45% | 89.55% |
| M09 | label smoothing | AdamW | 0.0003 | 32 | 0.0001 | 0.05 | constant | basic | 84.62% | 83.49% | 93.93% |
| M10 | cosine annealing | AdamW | 0.0003 | 32 | 0.0001 | 0.0 | cosine | basic | 82.50% | 80.66% | 92.68% |
| M11 | light color jitter | AdamW | 0.0003 | 32 | 0.0001 | 0.0 | constant | colorjitter | 82.50% | 81.82% | 91.72% |

## 3. 有数值依据的观察

1. **最佳配置是 M07**：val F1 = 89.19%，val Acc = 89.12%，val AUC = 95.50%；相对 M00 的 F1 +7.54 pp。
2. **学习率影响**：M01（1e-4）的 F1 为 82.90%，M02（1e-3）为 84.54%；基准 3e-4 为 81.66%。在这组小预算子集上，较高学习率更好。
3. **优化器影响**：M03（Adam）F1 = 83.88%，M04（SGD）F1 = 68.76%；AdamW 基准为 81.66%。
4. **Batch 影响**：M07（BS=16）F1 = 89.19%，M08（BS=64）F1 = 81.45%；基准 BS=32 为 81.66%。小 batch 往往带来更多更新步数，但 CPU 训练时间也更高。
5. **正则/损失影响**：M05（WD=0）F1 = 83.33%，M06（WD=1e-2）F1 = 81.27%，M09（LS=0.05）F1 = 83.49%；基准为 81.66%。
6. **调度/增强影响**：M10（Cosine）F1 = 80.66%，M11（ColorJitter）F1 = 81.82%；基准为 81.66%。

## 4. F03 最终轻量模型

- 配置来源：M07；训练集扩大到每类 3,000（6,000 张），训练 4 epochs。
- Val Accuracy：94.75%
- Val Precision：96.25%
- Val Recall：93.12%
- Val F1：94.66%
- Val AUC：98.55%
- 参数量：1,532,018；FP32 模型大小：5.84 MB。
- CPU 单图 P50 延迟：9.37 ms（输入 160，batch=1，cpu）。

## 5. 结论与边界

- 12 组实验全部为同一 MobileNetV3-Small 的单因素对比；M00 是基准，M11 只额外加 ColorJitter。
- 这是 CPU 降预算复现：2,000/800 子集、160 输入、2 epochs；不能把它冒充 80k 全量、224 输入的最终课堂成绩。
- 迁移到 AI Studio GPU 时，把 `input_size` 改为 224、`train_per_class` 改为全量或更大子集、`epochs` 增加，并保持同一 `val_select` 与同一 seed，即可得到正式版结果。

