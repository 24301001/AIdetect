# D 线报告填写稿（可直接粘到共享文档）

> 适用范围：只填 D 负责的“轻量模型 + 12 次调参”部分；经典 CNN、频率、数据增强、平台运行分别由 C/E/G 主笔，D 只提供本节内容和第 5、6 节的支撑数据。

## 先看分工：你该填哪几块

| 模板模块 | 是否由 D 填 | 怎么填 |
|---|---|---|
| 1. 项目成员 | 只提供姓名/学号 | 正文由 A 汇总 |
| 2. GitHub 地址 | 不主笔 | 确认 `tinyjudge_d/` 已上传，提供相对路径 |
| 3. 未在 AI Studio 找到相关 | 不主笔 | 提供检索关键词和截图，A 汇总 |
| 1. 项目选题和意义 | 不主笔 | 最多补一句“轻量模型便于部署”，不要抢 A 的段落 |
| 2. 相关工作 | 补一条引用 | 加 MobileNetV3 论文；其余由 A/E 组织 |
| 3. 数据选择与处理 | 不主笔 | 只在 4.4 说明“调参用固定子集 + val_select”，不重写 B 的数据章节 |
| 4.1 经典 CNN | 不填 | 归 C（VGG/ResNet18） |
| 4.2 频率 | 不填 | 归 E |
| 4.3 数据增强 | 不填 | 归 E；D 的 M11 ColorJitter 只放在 4.4 的调参里 |
| 4.4 轻量模型 | **D 主笔** | MobileNetV3-Small + 12 次调参 |
| 4.5 综合/强模型 | 不抢 | 先问 A 这块归谁；如果是 ResNet50/CLIP，归 E |
| 5. 模型比对 | **D 提供轻量模型一行 + 12 组调参表** | 全表由 F 汇总 |
| 6. 平台运行 | **D 提供模型/接口/延迟** | UI、AI Studio 发布归 G |

---

## 4.4 轻量模型：MobileNetV3-Small

### 4.4.1 模型结构与选择理由

D 线选择 MobileNetV3-Small 作为轻量对照。它使用深度可分离卷积、倒残差结构、SE 通道注意力和 h-swish 激活，在参数量明显小于 VGG16/ResNet18 的前提下保持较好的分类能力，适合回答“参数少是否也能保持准确率”的问题。

本项目的实现基于 PaddlePaddle 3.3.1 的 `paddle.vision.models.mobilenet_v3_small`，使用 ImageNet 预训练权重，并把原来的 1000 类分类头替换为 2 类分类头（0=REAL，1=FAKE）。

结构要点：

- 1 个 3×3 stem 卷积，stride=2，输出 16 通道，后接 BatchNorm 和 Hardswish；
- 11 个倒残差块（InvertedResidual），每个块包含 1×1 扩张卷积、3×3 或 5×5 深度卷积、1×1 线性投影；部分块带 SE 模块；
- 激活函数以 ReLU / Hardswish 为主，SE 内使用 HardSigmoid；
- 11 个 block 之后为 576 通道特征，接全局平均池化；
- 分类头为 `Linear(576→1024) → Hardswish → Dropout(0.2) → Linear(1024→2)`；
- 输出层 2 个神经元，配合 `CrossEntropyLoss`，模型内部不额外做 Softmax；
- 参数量 **1,532,018**，FP32 模型大小 **5.84 MB**。

### 4.4.2 超参数与 12 次调参

调参固定同一份训练子集和同一份 `val_select`，每次只改变一个主因素，所有 run 独立初始化，不从上一组实验续训。基线配置为 AdamW、lr=3e-4、batch=32、weight_decay=1e-4、2 epochs、seed=42。

| 编号 | 变量 | 配置 |
|---|---|---|
| M00 | 基准 | AdamW / lr=3e-4 / BS=32 / WD=1e-4 |
| M01 | 学习率↓ | lr=1e-4 |
| M02 | 学习率↑ | lr=1e-3 |
| M03 | 优化器 | Adam |
| M04 | 优化器 | SGD + momentum=0.9 |
| M05 | 权重衰减↓ | WD=0 |
| M06 | 权重衰减↑ | WD=1e-2 |
| M07 | 批大小↓ | BS=16 |
| M08 | 批大小↑ | BS=64 |
| M09 | 标签平滑 | label_smoothing=0.05 |
| M10 | 学习率调度 | Cosine Annealing |
| M11 | 数据增强 | 轻量 ColorJitter |

12 组全部为有效实验，单次约 195–244 秒（CPU），12 组合计约 40 分钟。M04 的 SGD 在 2 epoch 小预算下未收敛（F1 68.76%），作为负结果保留，不伪造。

### 4.4.3 调参结果

最佳配置为 **M07：AdamW / lr=3e-4 / batch=16 / WD=1e-4**，在 `val_select` 800 张上的结果为：

- Accuracy：**89.12%**
- F1：**89.19%**
- AUC：**95.50%**

相对 M00 的 F1（81.66%）提升 **+7.54 个百分点**。主要观察：

1. batch=16 明显优于 batch=32/64，小 batch 在固定子集上带来更多更新步数；
2. lr=1e-3 优于 3e-4 和 1e-4，但过高学习率需要更多 epoch 才能稳定；
3. Adam/AdamW 明显优于未 warmup 的 SGD；
4. weight_decay=0 或 1e-2、label smoothing=0.05 都没有超过基线；
5. Cosine 和 ColorJitter 在这组 2 epoch 小预算下没有正收益。

### 4.4.4 最终 F03 训练

用 M07 的配置在更大的训练子集上重训 F03：

- 训练集：每类 3,000 张，共 6,000 张；验证集：每类 800 张，共 1,600 张；
- 4 epochs，batch=16，AdamW，lr=3e-4，weight_decay=1e-4；
- 最佳 epoch=3，训练耗时 **1,110.69 秒**（约 18.5 分钟，CPU）；
- `val_select` 结果：Accuracy **94.75%**、Precision **96.25%**、Recall **93.12%**、F1 **94.66%**、AUC **98.55%**；
- 混淆矩阵：TN=771，FP=29，FN=55，TP=745；
- CPU 单图 P50 延迟：**9.37 ms**（160 输入，batch=1）。

### 4.4.5 是否修改网络结构

只把 ImageNet 的 **1000 类分类头替换为 2 类分类头**，backbone 不额外加注意力模块、不做双分支，以保证与 VGG16/ResNet18 的对比公平。输入在 CPU 复现中为 160×160；正式 AI Studio GPU 版应改为 224×224。

> 注意：以上 94.75% 是 `val_select` 子集上的结果，不是 `official_test` 的 20k 官方成绩。正式报告中的“最终测试成绩”应由 F 在 `official_test` 上统一跑一次后填写。

---

## 5. 模型比对：D 提供的内容

D 不主笔整节，只提供 MobileNetV3-Small 一行和 12 组调参表。其他模型由 C/E 提供，F 统一汇总。

### 5.1 轻量模型一行

| 模型 | 参数量 | 模型大小 | 输入 | Val Acc | Val F1 | Val AUC | CPU P50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MobileNetV3-Small（F03） | 1,532,018 | 5.84 MB | 160×160 | 94.75% | 94.66% | 98.55% | 9.37 ms |

### 5.2 12 组调参表

| Run | 变量 | Optimizer | LR | Batch | WD | LS | Scheduler | Aug | Val Acc | Val F1 |
|---|---|---|---|---:|---:|---:|---|---|---:|---:|
| M00 | baseline | AdamW | 3e-4 | 32 | 1e-4 | 0 | constant | basic | 83.38% | 81.66% |
| M01 | lr↓ | AdamW | 1e-4 | 32 | 1e-4 | 0 | constant | basic | 81.12% | 82.90% |
| M02 | lr↑ | AdamW | 1e-3 | 32 | 1e-4 | 0 | constant | basic | 85.38% | 84.54% |
| M03 | Adam | Adam | 3e-4 | 32 | 1e-4 | 0 | constant | basic | 85.25% | 83.88% |
| M04 | SGD | SGD | 3e-4 | 32 | 1e-4 | 0 | constant | basic | 66.38% | 68.76% |
| M05 | WD=0 | AdamW | 3e-4 | 32 | 0 | 0 | constant | basic | 84.25% | 83.33% |
| M06 | WD↑ | AdamW | 3e-4 | 32 | 1e-2 | 0 | constant | basic | 83.00% | 81.27% |
| M07 | BS↓ | AdamW | 3e-4 | 16 | 1e-4 | 0 | constant | basic | 89.12% | 89.19% |
| M08 | BS↑ | AdamW | 3e-4 | 64 | 1e-4 | 0 | constant | basic | 79.50% | 81.45% |
| M09 | LS | AdamW | 3e-4 | 32 | 1e-4 | 0.05 | constant | basic | 84.62% | 83.49% |
| M10 | Cosine | AdamW | 3e-4 | 32 | 1e-4 | 0 | cosine | basic | 82.50% | 80.66% |
| M11 | ColorJitter | AdamW | 3e-4 | 32 | 1e-4 | 0 | constant | colorjitter | 82.50% | 81.82% |

图：`figures/hpo_comparison.png`、`figures/training_curves.png`、`figures/confusion_matrix.png`、`figures/pr_curve.png`。

---

## 6. 平台运行：D 提供的内容

平台 UI 和 AI Studio 发布由 G 负责，D 提供模型和接口：

- 权重：`experiments/F03/best.pdparams`（Paddle 格式，不是 `.pt`）
- 配置：`experiments/F03/config.yaml`
- 推理入口：`src/predict.py`
- 预处理：RGB，resize 到 160×160（正式版 224），ImageNet mean/std 归一化
- 输出：`label`（REAL/FAKE）、`p_fake`、`confidence`、`action`（ACCEPT/REVIEW）、`latency_ms`
- 运行环境：PaddlePaddle 3.3.1；CPU 可回退，页面应显示实际设备和延迟
- 异常处理：图片解码失败、找不到 checkpoint、文件过大时给出提示，不要用随机权重冒充已训练模型

示例输出：

```json
{
  "label": "FAKE",
  "p_fake": 0.9955,
  "confidence": 0.9955,
  "action": "ACCEPT",
  "threshold": 0.5,
  "input_size": 160
}
```

---

## 2. 相关工作补一条引用

Howard A, Sandler M, Chu G, et al. Searching for MobileNetV3[C]//Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV). 2019: 1314–1324.

---

## 答辩时 D 的 1 分 45 秒

只讲三件事：

1. 为什么选 MobileNetV3-Small：参数量 1.53M、模型 5.84MB，适合轻量部署和现场演示；
2. 12 次调参怎么设计：固定子集 + 固定 val_select，每次只改一个因素，最佳是 M07（batch=16），F1 从 81.66% 提到 89.19%；
3. 最终 F03：val Acc 94.75%、F1 94.66%、AUC 98.55%，CPU 单图 9.37ms；承认这是 val_select 降预算结果，正式分数由 F 在 official_test 上跑。

可能被问：

- “为什么 batch=16 最好？”——固定子集下更新步数更多，但完整数据上要复核；
- “SGD 为什么这么差？”——2 epoch 小预算、无 warmup，未收敛，作为负结果保留；
- “有没有改结构？”——只替换 2 类分类头，backbone 不变；
- “为什么不用 224？”——CPU 预算所限，正式 GPU 版改 224。
