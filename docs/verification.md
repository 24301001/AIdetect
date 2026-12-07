# 本地验证记录

日期：2026-12-01（Asia/Shanghai）。本次交付完成代码、真实预训练加载、成对小规模实验和分析；没有执行两模型完整 10 轮训练或官方测试。

## 数据核对

本地原始 ZIP 的 SHA256 为 `4ac21387401c8a7899e8317e7c8f37c74276d40595c83ad87381e9a890321230`，与 hjy 的 `dist/RAW_SHA256SUMS.txt` 完全一致。

从已发布的 3.7 GB 分卷 ZIP 中用 HTTP Range 提取了团队 manifest 和 duplicates，仅传输 23,703,601 字节元数据；没有下载全量 224 PNG 包，也没有使用离线增强包。整包校验和未验证，原始图片则逐项按团队 SHA256 匹配并验证了解码与 CRC。

| split | REAL | FAKE | 总数 |
|---|---:|---:|---:|
| train | 40000 | 38961 | 78961 |
| val_select | 5000 | 4870 | 9870 |
| val_calib | 2500 | 2435 | 4935 |
| val_policy | 2500 | 2436 | 4936 |
| official_test | 10000 | 10000 | 20000 |

实际采用团队划分，未采用本地备选 provisional 划分。已发现的跨 split 字节重复为 0；官方测试内部有 38 张字节重复，保留不删。字节排重不证明已排除语义近重复。

## 代码和模型检查

- 13 项单元测试通过：随机流隔离、固定增强、退化位置差异、指标已知值、测试集隔离、跨 split 排重、重命名后的哈希映射、原图字节校验、成对初始化检查、截断下载拒绝等。
- `compileall` 通过；`git diff --check` 通过。
- 真实 ZIP → Paddle Dataset/DataLoader → GPU forward/backward 通过，输入 `[2,3,224,224]`、输出 `[2,2]`。
- 完整 PaddleClas 公开权重为 155,313,895 字节，SHA256 为 `f00a06ec8b7694629b429a60a33599f6746cd7ec4c7b2527c25a191bb805f8e3`。这是本地下载记录，未冒充官方单独发布的摘要。
- 275 个骨干张量严格匹配；仅二分类头重新初始化。重复 seed=42 时完整初始化指纹相同。
- 实例统计：23,584,610 个参数；含投影捷径的 Conv2D 共 55 个；16 个 bottleneck；1 个二分类 Linear。
- 已用保存的 F04 权重完成离线 CPU 单图推理，返回真实概率与 pilot 标记；该检查不是额外测试集成绩。

加载记录见 [pretrained_load_check.json](../results/pilot_20261201/pretrained_load_check.json)，模型结构见 [network_structure.json](../results/pilot_20261201/network_structure.json)。

## 实际运行范围

两模型各从同一公开预训练与同一二分类头初始化出发，各训练 2 轮。每类 512 张训练图，共 1024 张；每类 128 张 Val-Select，共 256 张；批大小 16。除 JPEG/Blur 外的已记录控制因素指纹完全一致。

| 模型 | clean Accuracy | Macro-F1 | 训练时长 |
|---|---:|---:|---:|
| F04 | 90.625% | 0.9062 | 33.94 秒 |
| F05 | 91.015625% | 0.9101 | 33.11 秒 |

完整 17 条固定条件、两模型共 34 行评测已完成，评测约 60.17 秒。增强在 resized/JPEG Q=30 上为 +11.72 pp，但在 native/Blur+JPEG 上为 −3.91 pp。clean NLL 为 F04=0.2089、F05=0.2221，说明轻微的 Accuracy 优势并不等于概率质量同步改善。所有这些都是 pilot 点估计。

详见 [enhancement_analysis.md](../results/pilot_20261201/enhancement_analysis.md)、[augmentation_ablation.csv](../results/pilot_20261201/augmentation_ablation.csv)。结果、逐样本预测和训练记录另有 [交付校验清单](../results/pilot_20261201/handoff_checksums.json)。

本地 pilot 权重仍保存在 `experiments/pilot_20261201/runs/F04/best.pdparams` 和 `F05/best.pdparams`；它们是完整可推理的模型参数，但不是完整训练预算的正式权重。`results/pilot_20261201/` 保存可随代码分享的小体积证据，Git 默认不收录大型权重。

## 环境和已观察到的限制

本机为 RTX 4060 Laptop、8 GB 显存、Python 3.9.13、Paddle GPU 3.2.2、CUDA 12.6。项目虚拟环境复用了全局数值/绘图库；没有修改全局 Anaconda 包。实际包版本见 [requirements-local-tested.txt](../requirements-local-tested.txt)。

Paddle 输出了 **编译 cuDNN 9.9、实际加载 cuDNN 9.5** 的版本警告。前后向、这次两模型训练与全部评测均成功；它只证明本次有界运行完成，不能据此保证长训练稳定。正式全量训练应由环境负责人统一兼容的 Paddle/cuDNN 组合，或使用已验证的 AI Studio 环境。保留了原始警告日志，没有隐藏该问题。

scikit-learn 对从 float32 softmax 转为 float64 后的概率行和发出精度警告；代码已用 `allclose` 检查概率合法性，分类分数未因该警告改变。未把数值精度警告作为模型失败或性能证据。Pandas 的可选 numexpr/bottleneck 版本提示及 ccache 缺失提示同样保留在日志中。

## 正式任务仍需执行的部分

当前没有全量 F04/F05 成绩、官方测试成绩或跨数据集成绩；F06 未启动。完整训练约为每个模型 78,961 张 × 10 轮，计算量明显高于本次 1024 张 × 2 轮；因此按“今晚先完成代码”的优先级，没有继续启动预计数小时的训练。

正式运行命令已写入 [README](../README.md)。完整预算训练与选择冻结后，才统一运行 official_test；不能将本页 pilot 分数放进 F01–F05 的正式排名表。

