# 训练指南

配置位于 `configs/clip`。先在人类准备数据集 DataLoader 与本地 Paddle checkpoint 后构造模型和 Paddle AdamW，然后调用 `Trainer.train_epoch(loader)`。C1/C2 使用 CE，C5 使用 CE，C6 设置 SupCon 权重，C7 设置 Adapter 层，C8/C9 选择 partial/full。

预处理建议 RGB、Resize 到覆盖 224 的短边、CenterCrop 224，并以 CLIP mean `(0.48145466,0.4578275,0.40821073)`、std `(0.26862954,0.26130258,0.27577711)` 归一化。训练增强应避免改变真实性标签。训练命令和验证命令由项目总入口接入后提供。
