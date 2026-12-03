# AIdetect — 经典 CNN 基线模型实验（C 角色）｜AI 生成图像检测（TinyJudge）

> **主要任务（C 角色）**：实现并训练经典 CNN 基线模型（VGG11/VGG16、ResNet18），在 CIFake 数据集上完成 F01/F02 实验，产出权重、日志、指标与汇总对比图表，供后续温度校准（F 角色）与报告整合使用。

基于 PaddlePaddle 的 AI 生成图像（AIGC）检测项目。使用 CIFake 数据集（REAL/FAKE 二分类，224×224），对比经典 CNN 基线模型（VGG11/VGG16、ResNet18），并预留调参、数据增强、温度校准等扩展实验。

## 复现步骤（完整流程）

以下步骤可从头复现全部 C 角色实验结果（Windows / CPU 环境验证通过）：

**Step 0 — 克隆与进入项目目录**

```bash
git clone <仓库地址> AIdetect
cd AIdetect
```

**Step 1 — 创建虚拟环境并安装依赖**（约 5 分钟）

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**Step 2 — 准备数据集**（首次运行会自动下载 CIFake 并划分，约 10–20 分钟，视网速而定）

```bash
python src/data/prepare_data.py
python src/data/smoke_test.py    # 应全部 PASS
```

**Step 3 — 检查训练管线**（用极小数据快速自检，约 1 分钟）

```bash
python src/train/smoke_test.py
```

**Step 4 — 训练实验**（CPU 耗时较长，建议挂后台运行）

```bash
# F02 = ResNet18（约 2.2h）
python src/train/run_experiment.py --model F02 --epochs 4
# F01_VGG11 = VGG11（约 3.3h）
python src/train/run_experiment.py --model F01_VGG11 --epochs 3
# F01 = VGG16（文档必做项，CPU 约 4–5h）
python src/train/run_experiment.py --model F01 --epochs 3
```

固定随机种子 `seed=42`；相同环境与相同数据划分下结果可复现（指标可能有轻微波动）。

**Step 5 — 生成模型结构对照表**

```bash
python src/train/network_table.py
```

**Step 6 — 生成汇总对比图表**（自动纳入 `experiments/` 下所有实验）

```bash
python src/eval/summary_compare.py
```

**Step 7 — 核对产物**

复现完成后应存在：
- `experiments/F01*/result/metrics_summary.json`、`weights/best.pdparams`
- `experiments/F02/result/metrics_summary.json`、`weights/best.pdparams`
- `artifacts/network_tables/` 结构对照表
- `artifacts/summary/` 五个汇总文件（表格 + 3 张图）

各步骤的详细说明见下文。

## 项目结构

```
AIdetect/
├── src/
│   ├── config_cpu.py        # 全局配置（数据路径、超参、模型映射）
│   ├── data/
│   │   ├── prepare_data.py  # 数据下载/解压/划分
│   │   ├── dataset.py       # CIFakeDataset 定义
│   │   ├── dataloaders.py   # DataLoader 构建
│   │   ├── transforms.py    # 训练/验证增广
│   │   └── smoke_test.py    # 数据管线自检
│   ├── models/
│   │   └── classic.py       # 经典 CNN 模型（VGG11/VGG16/ResNet18 等）
│   ├── train/
│   │   ├── run_experiment.py    # 实验入口（训练+评估一条龙）
│   │   ├── train.py             # Trainer 训练循环
│   │   ├── checkpoint.py        # 权重保存/加载
│   │   ├── plots.py             # 训练曲线图
│   │   ├── network_table.py     # 模型结构对照表
│   │   └── smoke_test.py        # 训练管线自检
│   └── eval/
│       ├── metrics.py           # 二分类指标（Acc/F1/AUC/MCC 等）
│       ├── evaluate.py          # 评估报告与曲线图
│       └── summary_compare.py   # 多实验汇总对比表与图
├── data/                    # 数据集（train/val/test）
├── experiments/             # 每次实验的产物（config、日志、指标、权重、图）
└── artifacts/               # 结构对照表、汇总对比图表
```

## 环境安装

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

依赖：PaddlePaddle 3.3.1、numpy、Pillow、matplotlib（CPU 训练即可运行）。

## 数据准备

```bash
python src/data/prepare_data.py
python src/data/smoke_test.py     # 自检数据管线
```

数据集为 CIFake（每类均衡划分）：训练 6000 张（REAL=3000 / FAKE=3000），验证选择集 1600 张。

## 训练实验

```bash
# F01 = VGG16（文档必做项），F01_VGG11 / F02 = ResNet18 等
python src/train/run_experiment.py --model F01 --epochs 3
```

每个实验输出到 `experiments/<run_id>/`：
- `config.json` — 完整运行配置
- `result/history.csv`、`metrics_summary.json` — 训练历史与最终指标
- `result/predictions.npz` — 验证集预测（供校准/错误分析复用）
- `weights/best.pdparams`、`last.pdparams` — 最优/末轮权重
- `figures/` — loss/acc 曲线、ROC、PR、混淆矩阵等

## 汇总对比

```bash
python src/eval/summary_compare.py
```

自动扫描 `experiments/*/result/metrics_summary.json`，输出到 `artifacts/summary/`：
- `summary_table.md` / `.csv` — 指标三线表
- `bar_metrics.png` — Accuracy/F1/AUC/MCC 对比
- `bar_params_time.png` — 参数量与训练时长对比
- `confusion_side_by_side.png` — 混淆矩阵并排对比

## 模型结构对照表

```bash
python src/train/network_table.py
```

输出各模型层数、参数量、输入输出尺寸到 `artifacts/network_tables/`。

## 当前结果（val_select，n=1600，seed=42）

| Run | Accuracy | Macro-F1 | AUC | MCC | Params | 训练时长 |
|---|---|---|---|---|---|---|
| F01 VGG11 | 0.8194 | 0.8194 | 0.8925 | 0.6389 | 128.8M | 3.3h |
| F02 ResNet18 | 0.8644 | 0.8632 | 0.9576 | 0.7414 | 11.2M | 2.2h |

结论：ResNet18 以约 8.7% 的参数量取得全面更优的性能；其错误模式为高精度低召回（FAKE 漏检较多），适合后续阈值调整/温度校准优化。
