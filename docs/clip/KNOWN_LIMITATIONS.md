# 已知限制

- 某些本机 Python 环境中的 Paddle 导入会遇到 Windows NumPy DLL 初始化错误；Mock 测试已在本机另一个可运行的既有 Paddle 环境完成。没有安装或下载依赖。
- ViT-B/16 的 state dict 兼容性需要真实 Paddle checkpoint 核对。PyTorch/Hugging Face 权重不能直接加载。
- RINE 的通道重要性形式是工程适配，需与论文和官方实现进一步对照。
- 预处理建议给出 CLIP 常用归一化值。实际 checkpoint 对应的 resize/crop 配置需由权重提供者确认。
- 当前仓库未含课程任务书或数据集实现。训练和特征提取 CLI 通过注入的 `module:function` 工厂接入 DataLoader 后才能执行；缓存入口要求工厂将预处理标记为确定性。
