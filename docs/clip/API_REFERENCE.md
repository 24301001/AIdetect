# API 参考

```python
model = LinearProbe(backbone=CLIPBackbone(pretrained_path="local.pdparams"))
logits = model(images)                     # [B,2]
logits, features = model(images, True)      # features [B,512]
embedding, layers = backbone(images, True)  # [B,512], [B,12,768]
```

CLIPBackbone 对本地路径调用 `paddle.load`，不调用网络接口，并逐项检查 state dict 键名和张量形状。`RINEHead(layers)` 返回融合表示，检测器负责分类。`SupervisedContrastiveLoss(features, labels)` 独立返回 SupCon 标量损失。checkpoint 工具保存模型、优化器、epoch 和元数据。

`scripts.clip.extract_features.extract_loader(...)` 的 `feature_type` 可选 `projected`（`[N,512]`）或 `intermediate`（`[N,12,768]`）；必须显式传入 `deterministic=True`。缓存附带 split、模型版本、预处理配置、特征类型、标签、generator_id 和 sample_id。
