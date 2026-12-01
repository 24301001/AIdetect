# 已知限制

- 当前机器没有安装 Paddle，网络无法访问配置的 PyPI 镜像，因此 Paddle API 与运行时行为未验证。
- ViT-B/16 的 state dict 兼容性需要真实 Paddle checkpoint 核对。PyTorch/Hugging Face 权重不能直接加载。
- RINE 的通道重要性形式是工程适配，需与论文和官方实现进一步对照。
- 预处理建议给出 CLIP 常用归一化值。实际 checkpoint 对应的 resize/crop 配置需由权重提供者确认。
- 当前仓库未含课程任务书、数据集接口、训练总入口。特征提取脚本需要集成 DataLoader 后才能执行。
