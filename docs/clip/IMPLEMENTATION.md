# 实现说明

所有网络和损失使用 PaddlePaddle。CLIPBackbone 是可审阅、可注入权重的 Paddle 原生 ViT-B/16 定义，checkpoint 必须是与其 state dict 键匹配的 Paddle 格式。未提供权重时可以构造随机初始化骨干用于接口开发，但该模型不具备预训练 CLIP 表征。

冻结骨干使用 no_grad。部分微调开放最后两个 block。完整微调开放骨干。Adapter 路径允许 Adapter 参数训练并冻结其余骨干参数。SupervisedContrastiveLoss 屏蔽无效标签和自身项，对没有正样本的 anchor 不计入均值。

真实 ViT-B/16 推理和训练尚未运行。扩展 Mock 测试在 Paddle 初始化阶段遇到 Windows NumPy DLL 错误，早期 5 项 Mock 测试通过；训练和数据加载没有在本阶段启动。代码仅使用现有环境，不执行依赖下载或安装。
