# TinyJudge D 线：MobileNetV3-Small + 12 次调参

本目录是课程项目 TinyJudge 中 **D（轻量模型与调参）** 的独立可复现实现。全部训练、推理、评估均使用 **PaddlePaddle 3.3.1**，没有使用 PyTorch。

## 1. 任务范围

- 模型：`paddle.vision.models.mobilenet_v3_small`，ImageNet 预训练，输出 2 类（0=REAL，1=FAKE）。
- 调参：M00–M11 共 12 组单因素实验。
- 最终模型：F03，使用最佳配置在更大的训练子集上重训。
- 交付：`best.pdparams`、`config.yaml`、`history.csv`、`summary.json`、`val_predictions.csv`、`results/hpo.csv`、`tuning_analysis.md`、图表。

## 2. 环境

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Paddle 缓存默认放在项目上一级的 `.paddlehome`（由 `src/common.py` 设置），避免写入用户目录失败。

## 3. 数据路径修正

B 给的 manifest 里 `file` 仍是 `cifake/train/...jpg`，而实际图片是 `cifake_224/{split}/{REAL|FAKE}/*.png`。本仓库不提交数据，请按 `data/README.md` 放置数据。

`src/common.py` 按下面的真实路径解析：

```text
CIFAKE/cifake_224/{split}/{REAL|FAKE}/{stem}.png
```

如果克隆到其他位置，用环境变量指向数据目录：

```powershell
$env:TINYJUDGE_CIFAKE_DIR = "D:\path\to\CIFAKE"
```

不要再按 manifest 原始 `file` 字段直接读图。

CIFAKE 划分（实际数量，去重后）：

| split | REAL | FAKE | total |
|---|---:|---:|---:|
| train | 40,000 | 38,961 | 78,961 |
| val_select | 5,000 | 4,870 | 9,870 |
| val_calib | 2,500 | 2,435 | 4,935 |
| val_policy | 2,500 | 2,436 | 4,936 |
| official_test | 10,000 | 10,000 | 20,000 |

## 4. 复现

```powershell
cd d_line
python scripts/run_all.py
```

或分步：

```powershell
python -m src.train --config configs/M00.yaml
python -m src.aggregate
python -m src.train --config configs/F03.yaml
python -m src.figures
python -m src.report
```

单图推理：

```powershell
python -m src.predict --image D:\path\to\image.png --checkpoint experiments/F03/best.pdparams
```

## 5. 本次 CPU 降预算说明

当前机器只有 CPU 版 PaddlePaddle（`paddle.device.is_compiled_with_cuda() == False`），因此本仓库的已跑结果使用：

- 输入 160×160（缓存 176×176 后随机裁剪）；
- M00–M11：每类 1,000 张训练、每类 400 张验证，2 epochs；
- F03：每类 3,000 张训练、每类 800 张验证，4 epochs；
- 选优只用 `val_select`，没有使用 `val_calib`、`val_policy`、`official_test`。

这是**降预算复现**，不能冒充 80k 全量、224 输入的正式课堂结果。迁移到 AI Studio GPU 时，把配置里的 `input_size` 改为 224、`train_per_class` 改大/全量、`epochs` 增加，其余接口不变。

## 6. 目录

```text
tinyjudge_d/
  configs/            M00-M11、F03
  src/
    common.py         路径、指标、缓存、seed
    data.py           CIFAKE 缓存与 Dataset
    model.py          Paddle MobileNetV3-Small
    train.py          单次训练/评估
    aggregate.py      汇总 hpo.csv、选 F03 配方
    figures.py        曲线、混淆矩阵、PR、样例图、延迟
    predict.py        单图推理
    report.py         自动生成 tuning_analysis.md 与 D 章节
  experiments/        M00-M11、F03 的权重/日志/预测
  results/            hpo.csv、f03_metrics.json、latency.json
  figures/            hpo_comparison.png、training_curves.png 等
  artifacts/          model_summary.txt
  docs/D_section.md   可直接粘到组报告
```

## 7. 关键约束

- 12 组实验全部是同一个 MobileNetV3-Small，不是 12 个不同模型。
- 每组独立初始化，不共享上一组训练终点。
- `val_calib`、`val_policy`、`official_test` 不参与调参。
- 失败/中断的 run 不计为有效调参；最终以 `results/hpo.csv` 的有效行为准。
