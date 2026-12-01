# 训练指南

配置位于 `configs/clip`，C1–C9 均有独立配置。先由项目数据层提供 DataLoader 和本地 Paddle checkpoint，再运行 `scripts/clip/train.py`。C1/C2 使用 CE，C5 使用 CE，C6 设置 SupCon 权重，C7 在选定 Block 插入 Adapter，C8/C9 分别选择 partial/full 微调。`configs/clip/finetune.yaml` 是模式索引参考，实际执行使用 C3、C4、C8、C9 各自配置。

预处理建议 RGB、Resize 到覆盖 224 的短边、CenterCrop 224，并以 CLIP mean `(0.48145466,0.4578275,0.40821073)`、std `(0.26862954,0.26130258,0.27577711)` 归一化。训练增强应避免改变真实性标签。训练命令和验证命令由项目总入口接入后提供。
