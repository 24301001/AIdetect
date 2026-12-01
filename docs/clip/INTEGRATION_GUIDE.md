# 集成指南

将 `src.models.clip` 和 `src.losses` 纳入 TinyJudge 包路径。数据 batch 提供 image 与 label，建议同时包含 generator_id、sample_id。输入 Paddle float tensor `[B,3,224,224]`，类别索引 REAL=0、FAKE=1。模型返回 raw logits，不做 Softmax、温度缩放或拒识。

目前仓库只有初始化占位提交，没有统一数据集、模型注册表或训练入口。总集成负责人需提供这些接口，再将 Trainer、Evaluator 与 DataLoader 接通。
