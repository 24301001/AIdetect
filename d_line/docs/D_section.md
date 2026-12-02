# D. 轻量模型与 12 次调参

## D.1 任务与模型

D 线负责 F03：MobileNetV3-Small。选择它的原因是深度可分离卷积、倒残差、SE 与 h-swish 带来的低参数量，适合与 VGG16、ResNet18 做“参数少是否仍能保持准确率”的对照。

## D.2 调参设计

在固定 `train` 子集与固定 `val_select` 上执行 M00–M11，每次只改变一个主因素：学习率、优化器、weight decay、batch size、label smoothing、学习率调度和 ColorJitter。所有 run 独立初始化，选优只看 `val_select`。

## D.3 结果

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

最佳 run 为 **M07**，val F1 = **89.19%**，val Acc = **89.12%**。最终 F03 在 6,000 张训练子集上重训后，val F1 = **94.66%**，val Acc = **94.75%**。

## D.4 图表

- `figures/hpo_comparison.png`：12 组调参对比
- `figures/training_curves.png`：F03 loss/accuracy 曲线
- `figures/confusion_matrix.png`：F03 混淆矩阵
- `figures/pr_curve.png`：F03 PR 曲线
- `figures/predictions/`：样例预测图

## D.5 局限

当前结果来自 CPU 降预算复现：M00–M11 为 160 输入、2,000/800 子集、2 epochs；F03 为 160 输入、6,000/1,600 子集、4 epochs。正式提交前应在 AI Studio GPU 上以 224 输入、完整 `train` 和相同 `val_select` 重跑；本仓库的配置和脚本可直接复用。

