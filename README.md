# TinyJudge 成员 E 的 F04/F05 实现

本目录基于 `24301001/AIdetect` 的 `hjy` 分支（`a5b6bc5c93bb8a8be99726275455904c7441e0ed`），补充 7.6 要求的 ResNet50_vd 强监督基线、CNNSpot 启发的 JPEG/Blur 增强、成对退化评测和自动分析。保留原有 `dist/` 数据说明。

代码使用 PaddlePaddle。ResNet50_vd 适配自 PaddleClas 官方源码，加载公开 ImageNet 权重；所有骨干张量必须匹配，仅重新初始化二分类头。不会自动换成普通 ResNet50 或随机初始化。

2026-12-01 已跑通真实预训练和成对 pilot：各 1024 张训练图、256 张 Val-Select、2 轮；clean Accuracy 为 F04=90.625%、F05=91.015625%。已导出 17 条条件 × 2 模型结果、权重、曲线与误判分析。完整 10 轮训练和官方测试尚未执行。入口见 [实验分析](results/pilot_20261201/enhancement_analysis.md)、[验证记录与环境限制](docs/verification.md)、[论文简述](docs/related_work.md)。

GitHub 交付入口：[cmr 分支](https://github.com/24301001/AIdetect/tree/cmr)、[pilot Release](https://github.com/24301001/AIdetect/releases/tag/cmr-f04-f05-pilot-20261201)。附件内容和下载方式见 [CMR 交付说明](dist/README_CMR_DELIVERY.md)。

## 环境

建议 Python 3.9–3.12、独立虚拟环境。CPU/GPU 包二选一；CUDA 安装命令参考 [Paddle 官方 Windows 文档](https://github.com/PaddlePaddle/docs/blob/develop/docs/install/pip/windows-pip_en.md)。以下为本机 CUDA 12.6 / RTX 4060 的方案：

```powershell
cd E:\desk\人工智能\AIdetect
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install paddlepaddle-gpu==3.2.2 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/ --timeout 120
.\.venv\Scripts\python.exe -m pip install -r requirements-enhancement.txt
```

无 GPU 时安装 `paddlepaddle==3.2.2`，运行命令加 `--device cpu`。CUDA、cuDNN 等依赖较大，CPU 正式训练会很慢。本机为节省重复安装时间创建了 `--system-site-packages` 的项目虚拟环境；实际包版本和运行验证记录见 `docs/verification.md`。

下文的 `python` 均指 `.venv` 中的解释器；在 PowerShell 可先运行 `.\.venv\Scripts\Activate.ps1`，或将每条命令的 `python` 换成 `.\.venv\Scripts\python.exe`。AI Studio/Linux 同样支持这些 Python 命令。

## 准备数据

本地 `../cifake-real-and-ai-generated-synthetic-images.zip` 有 120,000 张原始 32×32 JPEG。代码直接从 ZIP 读图，避免解压 12 万个文件或下载 3.7 GB 的 224 PNG 包。

先取数据组已发布的划分清单。下载器只读取 ZIP 的目录和 CSV 元数据；服务器不支持精确 Range 时会停止，绝不退化为下载整个图像包：

```powershell
python scripts/fetch_team_manifest.py
python scripts/prepare_enhancement_data.py --zip ../cifake-real-and-ai-generated-synthetic-images.zip --team-manifest data/local/team/manifest.csv
```

`hjy` 的 manifest 用 `file` 字段、图片可能重命名；适配器按原图 SHA256 匹配本地图片，保留原 split。准备阶段检查全部图像解码与跨 split 字节重复。训练和评测还会再次校验本次实际使用图片的字节哈希。

数据组清单若无法取得，可以先验证流程：

```powershell
python scripts/prepare_enhancement_data.py --zip ../cifake-real-and-ai-generated-synthetic-images.zip --output data/local/provisional
```

该替代划分会明确标为 `PROVISIONAL_NOT_TEAM_SPLIT`，不能直接与其他成员的成绩合表。正式协作以 B 提供的 manifest 为准。不要把 `cifake_224_aug` 当作 F04 输入；那会引入额外增强因素。`--root` 路径同样应指向经过本脚本哈希审计的原始文件，不能把 224 PNG 路径套在原始 JPG 哈希上。

## 权重和第一天加载测试

```powershell
python scripts/download_pretrained.py
python scripts/verify_pretrained.py --device gpu:0
python -m unittest discover -s tests -v
```

下载器验证远端总长度、逐块 Content-Range，并记录本地 SHA256；中断的 `.download` 可续传。下载来源为 PaddleClas 官方 URL，不把本地记录的哈希冒充官方发布的校验和。加载测试检查骨干键/形状、`[2,2]` 输出、有限反向梯度及同种子的相同初始化。

## 先跑小规模成对验证

```powershell
python scripts/run_enhancement.py --mode pilot --manifest data/local/cifake/manifest.csv --zip ../cifake-real-and-ai-generated-synthetic-images.zip --output experiments/pilot_001 --device gpu:0
```

默认两模型各训练 1 轮、每类 128 张，使用每类 64 张 Val-Select。pilot 会真实保存权重和日志，评估 17 种固定条件，但它只验证流程，不能当作完整成绩。每步输出保存在 `step_1.log` 等文件中；失败即停止，保留证据，不自动重试训练。

## 正式训练与评测

先检查 `configs/enhancement.yaml`，冻结共同设置后运行：

```powershell
python scripts/run_enhancement.py --mode full --manifest data/local/cifake/manifest.csv --zip ../cifake-real-and-ai-generated-synthetic-images.zip --output experiments/full_001 --device gpu:0 --batch-size 16
```

该命令顺序训练 F04/F05，默认各 10 轮，再做 Val-Select 评测。批大小 16 是 8 GB GPU 的起点；若改为 8/32，必须对两模型一起更改。显存不足或中断的运行不算完成。固定轮数保证预算一致；各自最佳 checkpoint 仅按 Val-Select Accuracy 选取，分数并列保留更早轮次。没有续训入口，重新试验请换输出目录，不能把上一轮终点作为新消融的初始化。

模型、增强、预算及其他成员的选型全部冻结后，统一打开官方测试集：

```powershell
python scripts/evaluate_enhancement.py --runs-root experiments/full_001/runs --output experiments/full_001/official_test --split official_test --final --device gpu:0
python scripts/analyze_enhancement.py --results experiments/full_001/official_test
```

`--final` 表示实验者已冻结选择，程序会在预测前落盘评测计划；这是显式流程标记，不能技术上阻止另开目录重复看测试分数。不得据测试表现调参。pilot 权重和测试子集不能进入该正式测试入口。

也支持单独执行一个模型，适合接入 C 的调度：

```powershell
python scripts/train_enhancement.py --run F04 --manifest data/local/cifake/manifest.csv --zip ../cifake-real-and-ai-generated-synthetic-images.zip --output experiments/manual_pair --device gpu:0
python scripts/train_enhancement.py --run F05 --manifest data/local/cifake/manifest.csv --zip ../cifake-real-and-ai-generated-synthetic-images.zip --output experiments/manual_pair --device gpu:0
```

## 交付文件

| 位置 | 内容 |
|---|---|
| `runs/F04/`、`runs/F05/` | `best.pdparams`、`last.pdparams`、`config.json`、`history.csv`、`summary.json`、环境和控制因素记录 |
| `results/augmentation_ablation.csv` | 每模型 × 退化条件的 Accuracy、Macro-F1、逐类 P/R/F1、混淆矩阵、AUROC、AP、NLL |
| `results/paired_comparison.csv` | F05−F04 的百分点差值 |
| `results/predictions/` | 逐样本标签、两类概率和预测，方便 F 的统一评测对接 |
| `results/enhancement_analysis.md` | 基于真实 CSV 自动生成的中文分析，标明 pilot/full、解释限制 |
| `results/*.png`、`failure_cases.csv` | 训练曲线、退化对比、混淆矩阵、最多 3 个实际误判 |
| `docs/related_work.md` | 已查阅的相关论文、对本项目的启发与差异 |

`experiments/`、`artifacts/` 和本地数据已被 Git 忽略。源码、配置、结果和分析放在 `cmr` 分支；两个 pilot 权重作为 Release 交付包附件提供，避免将大型二进制写入 Git 历史。

## 与其他成员对接

```python
from src.models import build_model
model = build_model("ResNet50_vd", num_classes=2, pretrained="artifacts/pretrained/ResNet50_vd_pretrained.pdparams")
# model(images) -> [N,2] logits; 0=REAL, 1=FAKE
```

`src/augmentation/` 可独立接入统一 Dataset，必须保持相同的 resize/crop、增强位置和独立随机流。它不依赖标签。`src/data/paddle_adapter.py` 提供 Paddle Dataset；完整跨成员接口说明见 `docs/e_handoff.md`。

离线预测示例：

```powershell
python scripts/predict_enhancement.py path/to/image.jpg --run-dir experiments/full_001/runs/F04 --device cpu
```

输出为未校准概率，校准与复核阈值由 F 在 Val-Calib/Val-Policy 完成。

F06 保持可选：没有“第 2 天 PaddleMIX CLIP 权重实际加载成功”且 P0 无阻塞的证据，本轮不启动 CLIP 依赖和训练，不阻塞 F04/F05。

## 成员 E 的交付打包

```powershell
python scripts/package_e_delivery.py
# 另需把两个 pilot 权重一起带走时，使用不同输出路径：
python scripts/package_e_delivery.py --include-pilot-weights --output output/E_F04_F05_with_pilot_weights.zip
```

包内明确标识 pilot；不含原始数据、虚拟环境和公开 ImageNet 初始化包。代码包带有真实 CSV、图表、训练日志和校验清单；带权重的包可直接做离线单图推理。正式完整权重需在全量训练完成后另行交付。

