# 命令与入口

## 构造统一检测器

仓库目前没有数据集实现和统一 CLI，因此由集成代码构造模型与 DataLoader：

```python
import paddle
from src.models.clip import CLIPDetector
from src.training import Trainer, seed_everything

seed_everything(42)
model = CLIPDetector(train_mode="frozen", pretrained_path="/local/clip.pdparams")
optimizer = paddle.optimizer.AdamW(learning_rate=1e-3, parameters=model.parameters(), weight_decay=0.01)
trainer = Trainer(model, optimizer)
history = trainer.fit(train_loader, validation_fn=lambda: evaluate(model, val_loader), epochs=20)
```

`train_loader` batch 至少包含 Paddle tensor `image` `[B,3,224,224]` 和 int64 `label` `[B]`。真实 CLIP checkpoint 的 Paddle state dict 键必须与实现匹配。RINE 和 SupCon 可按配置构造独立损失后注入 Trainer。

## 特征缓存

由确定性验证/测试 DataLoader 和纯冻结骨干生成 features，再调用 `save_feature_cache(path, features, labels, generator_ids, sample_ids, metadata)`。metadata 必须包含 split、model_version 和 preprocess。训练期间的随机增强或可训练骨干不适用于固定缓存。

## 验证边界

本机当前缺少 Paddle 和 pytest，以上命令仅描述集成 API，尚未在运行时执行。导入模块不会创建模型、读取数据或触发训练。
