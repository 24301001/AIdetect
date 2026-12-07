# CMR 成员 E 的代码和 pilot 交付

代码分支：[cmr](https://github.com/24301001/AIdetect/tree/cmr)。本分支以 `hjy` 数据交付版本为基础，补充 F04/F05，保留原有数据说明；未合并或覆盖其他成员分支。

试验日期为 2026-12-01，上传日期为 2026-12-07。所有权重和分数均为 **pilot 小规模流程验证**：每模型 1024 张训练图、256 张 Val-Select、2 轮。完整 10 轮训练、官方测试和 F06 尚未执行。

## 下载附件

[Release 页面](https://github.com/24301001/AIdetect/releases/tag/cmr-f04-f05-pilot-20261201)

| 附件 | 内容 |
|---|---|
| [E_F04_F05_cmr_code_and_pilot.zip](https://github.com/24301001/AIdetect/releases/download/cmr-f04-f05-pilot-20261201/E_F04_F05_cmr_code_and_pilot.zip) | 轻量代码包、配置、论文简述、真实日志、CSV 和图表 |
| [E_F04_F05_cmr_with_pilot_weights.zip](https://github.com/24301001/AIdetect/releases/download/cmr-f04-f05-pilot-20261201/E_F04_F05_cmr_with_pilot_weights.zip) | 上述内容，以及 F04/F05 的 best.pdparams 和对应运行记录 |
| 同名 `.zip.sha256` | 压缩包 SHA256 校验值 |

带权重的包不包含原始数据、虚拟环境或公开 ImageNet 初始化权重。其两个模型可直接用于离线推理；重新训练需要按照仓库 README 准备数据和 ImageNet 权重。

## 复核结果

F04 clean Accuracy 为 90.625%，F05 为 91.015625%，均来自同一份 256 张 Val-Select 子集。两模型共完成 34 行固定条件评测。不能把这些分数当作全量官方测试成绩。

- [增强消融 CSV](../results/pilot_20261201/augmentation_ablation.csv)
- [方法效果、失败条件和错误案例](../results/pilot_20261201/enhancement_analysis.md)
- [相关论文简述](../docs/related_work.md)
- [验证记录与实际环境警告](../docs/verification.md)

上传范围为成员 E 的本地交付。权重与日志保留 pilot 标记，未改变模型、数据划分或实验结果。
