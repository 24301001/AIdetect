# D 线交付清单（给组长）

## 1. 先看这几个文件

| 用途 | 文件 |
|---|---|
| 最终权重 | `experiments/F03/best.pdparams` |
| 最终配置 | `experiments/F03/config.yaml` |
| 12 组调参总表 | `results/hpo.csv` |
| 调参分析 | `tuning_analysis.md` |
| 报告 D 章节 | `docs/D_section.md` |
| 模型摘要 | `results/model_summary.txt` |
| 最终指标 | `results/f03_metrics.json` |
| 单图推理 | `src/predict.py` |

## 2. 组长要的图

| 图 | 文件 | 说明 |
|---|---|---|
| 12 组调参对比 | `figures/hpo_comparison.png` | M00–M11 的 val Acc/F1 |
| F03 训练曲线 | `figures/training_curves.png` | loss/accuracy |
| 混淆矩阵 | `figures/confusion_matrix.png` | REAL/FAKE |
| PR 曲线 | `figures/pr_curve.png` | precision-recall |
| 样例预测 | `figures/predictions/` | 4 张正确 + 4 张错误 |
| 数据划分 | `figures/dataset_split.png` | 五份 split 的数量 |

## 3. 当前实测结果

- 模型：MobileNetV3-Small，PaddlePaddle 3.3.1，参数量 1,532,018，FP32 5.84 MB。
- 最佳调参 run：M07（batch=16），val Acc 89.12%，val F1 89.19%。
- F03 最终：val Acc 94.75%，val F1 94.66%，val AUC 98.55%。
- CPU 单图 P50：约 9.4–10.0 ms（160 输入，batch=1）。

## 4. 必须说明的边界

当前是 CPU 降预算复现：

- M00–M11：160 输入、每类 1,000 训练、每类 400 验证、2 epochs；
- F03：160 输入、每类 3,000 训练、每类 800 验证、4 epochs；
- 不使用 `val_calib`、`val_policy`、`official_test` 调参；
- 正式课堂版应在 AI Studio GPU 上改为 224 输入、完整 `train`、更多 epochs，再重跑。

## 5. 给 G 的接口

`src/predict.py` 输出：

```json
{
  "label": "FAKE",
  "p_fake": 0.9955,
  "confidence": 0.9955,
  "action": "ACCEPT",
  "threshold": 0.5,
  "input_size": 160
}
```

G 只需要调用 `predict(image_path, checkpoint, input_size)`，不要自己加载模型结构。
