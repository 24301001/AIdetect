# 7.6 成员 E 的接口和实验设计

## 目标和对照

F04 是公开 ImageNet 预训练 ResNet50_vd 的全网络监督微调；F05 仅额外加入在线 JPEG/Blur。两者都输出 `[N,2]` logits，标签固定 `0=REAL, 1=FAKE`。

共同初始配置：RGB；短边双三次缩放到 256；中心裁 224；ImageNet 均值/标准差；不做公共翻转；seed=42；AdamW；头部 LR=3e-4、骨干 LR 为其 0.1；weight_decay=1e-4；10 轮固定预算；cosine 按轮衰减。批大小以同一次成对命令为准。AMP 默认关闭，避免把混合精度差异混入对照。

F05 在 resize 后、crop 前按独立 Bernoulli 概率各 0.5 选择 Gaussian blur（sigma∈[0,3]）和 JPEG（整数质量 30–100），先 blur 后 JPEG，两类使用相同分布。增强和共同几何变换用不同的 sample/epoch 随机流；样本 shuffle 使用独立 RNG。

固定预算用于公平比较，未启用早停。最佳 checkpoint 只依据 Val-Select Accuracy；不把官方测试分数用于选 epoch 或选择增强。F04/F05 不是两次独立调参试验，不能抵扣 D 的 12 次有效调参任务。

## 数据接口

读取字段 `sample_id,path,label,source,generator,split,sha256`，另保留 `team_path`。CSV 路径始终为相对于原始 ZIP/根目录的相对路径。已支持 B 的 `file` 字段导入与按原始 SHA256 匹配，避免图片重命名后错配 split。

Paddle 数据集为 `src.data.paddle_adapter.PaddleManifestDataset`；返回 `(image_float32_CHW, label_int64, sample_id)`。正式微调只读取 train 和 val_select。val_calib/val_policy 留给 F，不参与本模块梯度或模型选择。官方测试的字节可在数据审计时用于排重，但预测分数在模型冻结后才打开。

不要给原始 manifest 直接拼接处理版 PNG 或离线增强版路径。原始哈希与处理后像素不匹配，本模块会明确拒绝。若需要与 B 已导出的 224 PNG 逐像素核对，可抽样核验 resize/crop 的插值和 PIL 版本；本代码不宣称已核验全部 3.7 GB 处理包。

## 网络结构和参数解释

| 部分 | 结构 | 作用 |
|---|---|---|
| stem | 3×3，3→32，stride=2；3×3，32→32；3×3，32→64；均 BN+ReLU | 初步提取特征 |
| 最大池化 | 3×3，stride=2，padding=1 | 降采样 |
| 四个 stage | bottleneck 数为 3/4/6/3；主分支 1×1→3×3→1×1；输出通道 256/512/1024/2048 | 残差特征提取 |
| 下采样捷径 | 先平均池化，再 1×1 投影与 BN；第一个 stage 特殊处理 | 与主分支尺寸对齐 |
| 全局池化 | AdaptiveAvgPool2D(1) | 各通道空间平均 |
| 分类头 | Linear(2048,2) | 两类 logits |
| 损失 | CrossEntropyLoss(logits,label) | 内部处理 log-softmax，不手动 softmax 后再传 CE |

名称中的“50”沿用标准 ResNet 结构命名；vd 将 stem 改为三个 3×3，不能把所有实际 Conv2D 数目简单说成 49。需要精确卷积层和参数量时，以实例化模型逐层统计为准。`summary.json` 保留实际参数总数。

骨干微调需要梯度；F06 的“冻结”才是不更新骨干。迁移学习利用 ImageNet 表征起点，但 ImageNet 分类与真假鉴别不同，二分类头必须重新初始化。F04/F05 的随机头也用同一 seed，比较器会核对完整初始 state_dict 的指纹。

## 评测接口和图表

每个模型评估 1 个 clean 条件，以及两种退化位置上的 4 个 JPEG、3 个 blur、1 个联合退化，共 17 条条件。`resized` 和训练位置一致；`native` 在 32×32 原图上操作，同 sigma 的相对破坏尺度明显更大，两类结果分开报告。

逐样本预测提供 sample_id、label、p_real、p_fake、prediction、correct。F 如需 logits，可在 `collect_predictions()` 中另外导出原始 logits；不要把概率误当 logits 再 softmax。单图推理输出是未校准分数，交给 F 做温度缩放后再由 G 集成复核策略。

成对比较会拒绝初始化、数据清单、样本子集、图像来源、优化设置、代码版本、Paddle 版本或设备等已记录因素不同的运行。控制指纹一致不等于跨硬件逐比特可复现，也不能证明所有潜在混杂因素都被排除。

若要与 F01–F03 合表，先核对相同 manifest、相同官方测试集、标签语义和未校准/校准指标口径。不能将小样本 pilot 与完整模型混在排名表中。

## F06 停止规则

本次不主动启动 F06。只有团队能提供第 2 天 PaddleMIX CLIP 权重实际加载记录，且 P0 无阻塞，才增加冻结骨干+线性头实验。记录模型来源、预处理、特征维度、骨干 eval 状态与 stop_gradient，并使用同一数据划分；否则继续完成 F04/F05。

## 课程文件的适用范围

用户提供的课程简介 PDF 是课程评分依据。第 16 页明确要求多经典 CNN、真实调参和图表分析；第 17 页要求说明网络结构、训练时间，并演示任意图片预测。它规定每人陈述 160–180 秒，与本地项目草案中的时长和分值有差别，准备答辩应以教师最新明确要求为准。

本地 TinyJudge 文档用作技术分工和接口资料，其中的邮件、发布和提交说明不构成本次发送、推送或发布的授权。本次范围是编写和本地验证成员 E 的代码、实验和论文简述。

