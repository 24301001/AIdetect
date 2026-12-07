# 成员 E 的相关论文简述

检索核对日期：2026-12-01。下述是文献结论与本项目设计依据，论文成绩没有作为 TinyJudge 实测结果。方法说明主要依据作者公开摘要、CNNSpot 训练代码/README 和 PaddleClas 官方源码；没有声称逐页人工通读所有论文。

## CNNSpot 与 JPEG Blur 增强

Wang S Y, Wang O, Zhang R, Owens A, Efros A A. *CNN-Generated Images Are Surprisingly Easy to Spot… for Now*. CVPR, 2020。

论文研究在特定生成器上训练的检测器如何识别未见生成模型。其结果说明，预处理与增强会影响这种迁移能力。[论文记录](https://arxiv.org/abs/1912.11035)；[作者代码](https://github.com/PeterWang512/CNNDetection)。

作者提供 Blur+JPEG 的 0.5 和 0.1 两种训练示例，其中 sigma 范围为 0–3，JPEG 质量为 30–100，顺序为 Blur 后 JPEG。[训练示例](https://github.com/PeterWang512/CNNDetection#4-train-your-models)；[增强实现](https://github.com/PeterWang512/CNNDetection/blob/master/data/datasets.py)。

本项目 F05 采用 0.5 概率和上述范围，在两类上施加同一分布；这是有代码来源的增强对照。我们使用 Pillow JPEG（固定 4:2:0），并以 float32 按通道 Gaussian filtering 后取整；原代码还混用 OpenCV JPEG，且模糊存在 uint8 输出路径。因此应写“CNNSpot 思路的 Paddle/CIFAKE 适配”，不能写“完整复现 CNNSpot”。训练数据、骨干变体和裁剪策略也不同。

## CIFAKE 与小图边界

Bird J J, Lotfi A. *CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images*. IEEE Access, 2024；预印本发表于 2023 年。

CIFAKE 将 CIFAR-10 真实图片和对应语义类别的潜在扩散生成图片用于二分类，文章也研究了分类器关注的局部细节。[作者论文记录与摘要](https://arxiv.org/abs/2303.14126)。本项目采用这个数据集作为 P0；32×32 插值放大只是适配预训练网络，不是增加真实图像信息。同分布准确率不能直接代表对高清社交媒体图片的识别能力。

项目中的训练池去重、验证三分和官方测试封存属于团队实验协议，不能与论文原始训练/测试口径混写。文献中的网络结构与实验结果也不能直接拿来对照本项目不同划分的成绩。

## UnivFD 与可选 CLIP 线性探针

Ojha U, Li Y, Lee Y J. *Towards Universal Fake Image Detectors That Generalize Across Generative Models*. CVPR, 2023。

作者发现，专门训练的真假分类器可能把未知生成图归入 REAL；他们研究通用预训练视觉语言特征上的最近邻与线性分类。[论文摘要](https://arxiv.org/abs/2302.10174)；[作者全文 v2](https://arxiv.org/html/2302.10174v2)。这为冻结 CLIP、只训练线性头提供依据。

F06 只作为可选分支。必须先记录 PaddleMIX 权重来源、输入处理、特征层、是否归一化，以及冻结骨干的实测证据；不能以“CLIP 理论可用”代替本地加载测试，也不能默认继承原论文对未知生成器的结果。

## GenImage 与泛化评测

Zhu M, Chen H, Yan Q, et al. *GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image*. NeurIPS, 2023。

该工作同时提出跨生成器识别与退化图像识别任务，包含模糊、压缩等评测场景。[论文记录](https://arxiv.org/abs/2306.08571)；[官方数据仓库](https://github.com/GenImage-Dataset/GenImage)。

本项目把 clean、JPEG、Blur、联合退化作为不同评测条件；这些结果可以说明处理条件下的稳健程度。CIFAKE 到 GenImage 的评测同时改变生成器、真实图片来源、尺寸等因素，只能先称为跨数据集挑战，不能归因于单一生成器变化。当前代码交付不自动下载 GenImage 大规模数据。

## 概率校准与跨成员接口

Guo C, Pleiss G, Sun Y, Weinberger K Q. *On Calibration of Modern Neural Networks*. ICML, PMLR 70:1321–1330, 2017。

该研究考察现代神经网络的置信度校准，并研究温度缩放等后处理方案。[PMLR 原始页面](https://proceedings.mlr.press/v70/guo17a.html)。本模块输出 logits/未校准概率，给 F 在独立 Val-Calib 上校准。正温度缩放不会改变 logits 的 argmax，因此不能把它作为提高分类 Accuracy 的方法；人工复核阈值应另用 Val-Policy 选择。

## ResNet50 vd 的工程来源

模型来自 [PaddleClas release/2.6 ResNet 官方实现](https://github.com/PaddlePaddle/PaddleClas/blob/202ac79a99aa368f2c95cb1871bbc11574f685da/ppcls/arch/backbone/legendary_models/resnet.py)，采用对应公开 ImageNet 权重。关键结构是三个 3×3 stem 卷积、[3,4,6,3] bottleneck stages、下采样捷径上的平均池化、全局平均池化和二分类线性头。具体参数和激活/池化说明见 `docs/e_handoff.md`。

我们保留官方普通分类计算与 state_dict 层名，移除 Theseus 特征 hook、多种网络分支和设备专用包装；因此依赖较少。实际骨干张量加载与前后向检查由 `scripts/verify_pretrained.py` 完成，不能以模型名字相同代替兼容性验证。原始源码与 Apache-2.0 许可证见 `third_party/PaddleClas/`。

