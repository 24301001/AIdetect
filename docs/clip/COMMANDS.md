# 命令与入口

## 构造统一检测器

仓库目前没有数据集实现。训练 CLI 通过用户提供的 Python 工厂函数接收 DataLoader：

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

在团队提供 `module:function` 数据集工厂后，可运行：

```powershell
python scripts/clip/train.py --config configs/clip/linear.yaml --dataset-factory project.data:build_loaders --output runs/clip-c1
python scripts/clip/extract_features.py --dataset-factory project.data:build_feature_loader --split train --feature-type projected --output features/train.npz
```

训练工厂接收解析后的配置，返回 `(train_loader, validation_loader)`。运行训练前，必须在 YAML 中将 `pretrained_path` 设为现有本地 Paddle checkpoint 路径；缺少该项时 CLI 会报错，不会用随机骨干启动正式训练。缓存工厂接收命令参数，返回 `(frozen_model, loader, metadata)`。metadata 包含 `model_version`、`preprocess` 和 `deterministic: true`。`--feature-type intermediate` 可缓存 `[N,12,768]` CLS 特征；默认 `projected` 缓存 `[N,512]`。缓存命令拒绝非确定性预处理和任何含可训练参数的骨干。

## 验证边界

当前可用 Paddle 环境在导入阶段遇到 Windows NumPy DLL 初始化错误，因此扩展 Mock 测试和上述训练/缓存命令尚未完成运行时执行。导入模块不会创建模型、读取数据或触发训练；本实现未下载或安装依赖。
