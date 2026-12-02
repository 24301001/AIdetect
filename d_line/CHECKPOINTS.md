# Checkpoints

本仓库只提交最终 F03 权重，避免把 12 个中间 checkpoint 都塞进 Git：

- 最终轻量模型：`experiments/F03/best.pdparams`（Paddle 格式，约 6.1 MB，参数量 1,532,018）
- 12 组调参的 `config.yaml`、`history.csv`、`summary.json`、`val_predictions.csv` 全部保留在 `experiments/M00`–`M11`。
- 12 个中间 `best.pdparams` 没有提交；它们可由 `scripts/run_all.py` 重新生成，或在本地 `TinyJudge_D_deliverables.zip` 中获取。

加载方式：

```python
import paddle
from src.model import build_model

model = build_model(num_classes=2, pretrained=False)
model.set_state_dict(paddle.load("experiments/F03/best.pdparams"))
model.eval()
```
