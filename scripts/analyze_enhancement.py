"""Generate the E handoff report and figures using completed evaluations only."""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiment_io import file_hash, write_csv


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def make_figures(results, plan, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                        "savefig.dpi": 180, "axes.spines.top": False, "axes.spines.right": False})
    stages = sorted({r["stage"] for r in rows if r["condition"] != "clean"})
    fig, axes = plt.subplots(len(stages), 1, figsize=(11, 4 * len(stages)), squeeze=False)
    for ax, stage in zip(axes[:, 0], stages):
        for run, color in (("F04", "#386cb0"), ("F05", "#d95f02")):
            part = [r for r in rows if r["run_id"] == run and (r["stage"] == stage or r["condition"] == "clean")]
            ax.plot([r["condition"] for r in part], [float(r["accuracy"]) for r in part],
                    marker="o", label=run, color=color)
        ax.set(ylim=(0, 1.02), ylabel="Accuracy", title=f"{plan['scope']} / {plan['split']} / corruption at {stage} resolution")
        ax.grid(axis="y", alpha=.25)
        ax.legend()
        ax.tick_params(axis="x", labelrotation=25)
    fig.tight_layout()
    fig.savefig(results / "corruption_accuracy.png")
    plt.close(fig)
    run_root = Path(plan["runs_root"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for run, color in (("F04", "#386cb0"), ("F05", "#d95f02")):
        history = read_csv(run_root / run / "history.csv")
        x = [int(r["epoch"]) for r in history]
        axes[0].plot(x, [float(r["train_loss"]) for r in history], color=color, marker="o", label=run+" train")
        axes[0].plot(x, [float(r["val_loss"]) for r in history], color=color, linestyle="--", marker="o", label=run+" val")
        axes[1].plot(x, [float(r["val_acc"]) for r in history], color=color, marker="o", label=run+" val")
        for ax in axes:
            ax.set_xticks(x)
    axes[0].set(xlabel="Epoch", ylabel="Cross entropy", title="Training and validation loss")
    axes[1].set(xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1.02), title="Val-Select accuracy")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(results / "training_curves.png")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, run in zip(axes, ("F04", "F05")):
        r = next(r for r in rows if r["run_id"] == run and r["condition"] == "clean")
        matrix = np.array([[int(r["tn"]), int(r["fp"])], [int(r["fn"]), int(r["tp"])]])
        ax.imshow(matrix, cmap="Blues", vmin=0)
        for (i, j), v in np.ndenumerate(matrix):
            ax.text(j, i, str(v), ha="center", va="center", color="white" if v > matrix.max()/2 else "black")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["REAL", "FAKE"],
               yticklabels=["REAL", "FAKE"], xlabel="Predicted", ylabel="True", title=run+" clean")
    fig.tight_layout()
    fig.savefig(results / "confusion_matrices.png")
    plt.close(fig)


def failure_cases(results, plan):
    from src.data.enhancement_data import ImageStore, read_manifest
    import matplotlib.pyplot as plt
    from PIL import Image
    run_root = Path(plan["runs_root"])
    config = json.loads((run_root / "F04/config.json").read_text(encoding="utf-8"))
    lookup = {r["sample_id"]: r for r in read_manifest(config["manifest"])}
    predictions = {run: {r["sample_id"]: r for r in read_csv(results / "predictions" / f"{run}_resized_clean.csv")}
                   for run in ("F04", "F05")}
    candidates = []
    for sample_id, a in predictions["F04"].items():
        b = predictions["F05"][sample_id]
        a_correct, b_correct = int(a["prediction"]) == int(a["label"]), int(b["prediction"]) == int(b["label"])
        if a_correct and b_correct:
            continue
        case_type = "both_wrong" if not a_correct and not b_correct else "F05_corrected" if b_correct else "F05_regressed"
        candidates.append({"sample_id": sample_id, "label": int(a["label"]), "case_type": case_type,
            "f04_prediction": int(a["prediction"]), "f04_p_fake": float(a["p_fake"]),
            "f05_prediction": int(b["prediction"]), "f05_p_fake": float(b["p_fake"]),
            "path": lookup[sample_id]["path"],
            "ranking_confidence": max(float(a["p_fake"]), float(a["p_real"]), float(b["p_fake"]), float(b["p_real"]))})
    candidates.sort(key=lambda r: r["ranking_confidence"], reverse=True)
    picked = []
    for case_type in ("both_wrong", "F05_corrected", "F05_regressed"):
        match = next((r for r in candidates if r["case_type"] == case_type), None)
        if match:
            picked.append(match)
    for row in candidates:
        if len(picked) == 3:
            break
        if row not in picked:
            picked.append(row)
    if not picked:
        return 0
    write_csv(results / "failure_cases.csv", picked)
    store = ImageStore(root=config["source"].get("root"), archive=config["source"].get("zip"))
    fig, axes = plt.subplots(1, len(picked), figsize=(4 * len(picked), 4), squeeze=False)
    for ax, row in zip(axes[0], picked):
        image = store.image(row["path"])
        ax.imshow(image.resize((224, 224), Image.Resampling.NEAREST))
        label = "FAKE" if int(row["label"]) else "REAL"
        a = "FAKE" if row["f04_prediction"] else "REAL"
        b = "FAKE" if row["f05_prediction"] else "REAL"
        ax.set_title(f"{row['case_type']} / true {label}\nF04 {a}, p_fake={row['f04_p_fake']:.3f}\nF05 {b}, p_fake={row['f05_p_fake']:.3f}")
        ax.axis("off")
    fig.suptitle("Observed clean-image errors; original 32x32 pixels enlarged for inspection")
    fig.tight_layout()
    fig.savefig(results / "failure_cases.png")
    plt.close(fig)
    store.close()
    return len(picked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True)
    args = parser.parse_args()
    results = Path(args.results)
    summary = json.loads((results / "evaluation_summary.json").read_text(encoding="utf-8"))
    if summary["status"] != "completed":
        raise ValueError("cannot analyze an incomplete evaluation as a completed experiment")
    if file_hash(results / "augmentation_ablation.csv") != summary["csv_sha256"] or file_hash(results / "evaluation_plan.json") != summary["plan_sha256"]:
        raise ValueError("evaluation files changed after completion")
    plan = json.loads((results / "evaluation_plan.json").read_text(encoding="utf-8"))
    rows = read_csv(results / "augmentation_ablation.csv")
    make_figures(results, plan, rows)
    count = failure_cases(results, plan)
    index = {(r["run_id"], r["stage"], r["condition"]): r for r in rows}
    pairs, lines = [], []
    for c in plan["conditions"]:
        a, b = (index[r, c["stage"], c["condition"]] for r in ("F04", "F05"))
        delta = 100 * (float(b["accuracy"]) - float(a["accuracy"]))
        pairs.append({"stage": c["stage"], "condition": c["condition"], "f04_accuracy": a["accuracy"],
            "f05_accuracy": b["accuracy"], "delta_accuracy_pp": delta,
            "f04_macro_f1": a["macro_f1"], "f05_macro_f1": b["macro_f1"]})
        lines.append(f"| {c['stage']} | {c['condition']} | {100*float(a['accuracy']):.2f} | {100*float(b['accuracy']):.2f} | {delta:+.2f} | {float(a['macro_f1']):.4f} | {float(b['macro_f1']):.4f} |")
    write_csv(results / "paired_comparison.csv", pairs)
    clean = pairs[0]
    nonclean = pairs[1:]
    best = max(nonclean, key=lambda r: r["delta_accuracy_pp"])
    worst = min(nonclean, key=lambda r: r["delta_accuracy_pp"])
    per_class_lines = []
    for run in ("F04", "F05"):
        clean_row = next(r for r in rows if r["run_id"] == run and r["condition"] == "clean")
        degraded = min((r for r in rows if r["run_id"] == run and r["condition"] != "clean"), key=lambda r: float(r["accuracy"]))
        per_class_lines.append(f"{run} 的 clean Recall：REAL={100*float(clean_row['recall_real']):.2f}%，FAKE={100*float(clean_row['recall_fake']):.2f}%；"
            f"其最低退化 Accuracy 为 {100*float(degraded['accuracy']):.2f}%（{degraded['stage']}/{degraded['condition']}）。")
    per_class_text = "\n\n".join(per_class_lines)
    clean_metrics = {run: next(r for r in rows if r["run_id"] == run and r["condition"] == "clean") for run in ("F04", "F05")}
    clean_predictions = {run: {r["sample_id"]: r for r in read_csv(results / "predictions" / f"{run}_resized_clean.csv")}
                         for run in ("F04", "F05")}
    corrected = regressed = persistent = 0
    for sample_id, a in clean_predictions["F04"].items():
        b = clean_predictions["F05"][sample_id]
        a_ok, b_ok = a["prediction"] == a["label"], b["prediction"] == b["label"]
        corrected += int(not a_ok and b_ok)
        regressed += int(a_ok and not b_ok)
        persistent += int(not a_ok and not b_ok)
    scope = "小规模流程验证（pilot），不能当作完整 F04/F05 成绩" if plan["scope"] == "pilot" else "完整训练模型的评估"
    text = f"""# ResNet50_vd 增强对照分析

## Material Passport

- 模式：run；状态：COMPLETED。
- 范围：{scope}。
- 评估集合：{plan['split']}，两模型均为 {plan['n']} 张相同图片。
- 证据：augmentation_ablation.csv、逐样本 predictions、训练目录 config/history/summary/权重。
- 对照因素指纹：`{plan['controlled_factors_hash']}`。

## 实测比较

| 退化位置 | 条件 | F04 Accuracy % | F05 Accuracy % | 差值 pp | F04 Macro-F1 | F05 Macro-F1 |
|---|---|---:|---:|---:|---:|---:|
""" + "\n".join(lines) + f"""

干净图像上，F05 相对 F04 的 Accuracy 差值为 {clean['delta_accuracy_pp']:+.2f} 个百分点。
所测退化条件中，最大差值出现在 {best['stage']}/{best['condition']}（{best['delta_accuracy_pp']:+.2f} pp），
最小差值出现在 {worst['stage']}/{worst['condition']}（{worst['delta_accuracy_pp']:+.2f} pp）。
这里的“最大/最小”只描述预先设置的条件，不能据此反向修改测试配置后继续报同一测试成绩。

{per_class_text}

clean NLL（越低越好）为 F04={float(clean_metrics['F04']['nll']):.4f}、F05={float(clean_metrics['F05']['nll']):.4f}；
ROC-AUC 为 F04={float(clean_metrics['F04']['roc_auc']):.4f}、F05={float(clean_metrics['F05']['roc_auc']):.4f}。
Accuracy、排序质量和概率质量回答不同问题，应分别报告，不能只依据一个指标认定全面改善。

## 方法解释与失败边界

F04/F05 使用同一 PaddleClas ImageNet 预训练骨干、同一初始化（含二分类头）、同一数据划分、
优化器、学习率、批大小和固定训练轮数。F05 仅增加 Blur 后 JPEG 的独立随机增强；REAL/FAKE 采用同一分布。
比较器核对了上述控制因素、配置文件、样本顺序指纹和权重哈希。

JPEG 和模糊会改变高频细节与局部纹理。增强有可能减少模型对脆弱线索的依赖，也可能抹去本来有用的生成痕迹，
造成干净图像精度下降或欠拟合。该机制是论文启发下的解释假设；本实验没有测量模型内部特征的因果变化。
若某项实测差值为负，应如实保留，不能只展示改善条件。

本轮只比较“无组合增强”和“JPEG+Blur 组合增强”，不能将差异单独归因于 JPEG 或 Blur。
若需要分别归因，需另设仅 JPEG、仅 Blur 的训练臂，保持相同预算并在测试前确定方案。

`resized` 在双三次放大到短边 256 后、中心裁剪前施加退化，与训练增强位置相同；
`native` 在原始 32×32 上先退化，再走同一预处理，是额外的处理位置挑战。
同一个 sigma 在这两种分辨率下破坏的相对尺度不同，结果应分开解读。JPEG/Blur 是附加退化，
原始 CIFAKE 本身已是 JPEG；放大到 224×224 不会产生新的真实细节。

## 错误案例

已导出 {count} 个实际干净图像误判，见 failure_cases.csv 与 failure_cases.png（如没有误判则不生成这两个文件）。
在整份 clean 评测子集中，F05 纠正了 F04 的 {corrected} 个错误，同时新增 {regressed} 个错误；两模型共同误判 {persistent} 张。
案例优先从共同误判、F05 纠正、F05 新增错误三类各取一例，并在各类按原始置信度排序；不代表总体错误分布。展示原始 32×32 像素的放大图，
不能仅凭缩略图认定误判原因；应结合类别、分数以及退化前后是否翻转逐例核对。

## 证据限制与后续执行

本报告是单个随机种子的点估计，未做独立重复实验，不能声称统计显著、普遍优于基线或证明跨生成器泛化。
{"当前只验证了少量样本和短训练流程；正式结论须使用同一配置完成两模型完整预算训练。" if plan['scope'] == 'pilot' else "模型及超参的选择仅应基于 Val-Select；最终测试后不得继续利用测试分数调参。"}
{"当前未使用 official_test；待训练、增强设置和模型选择冻结后，再执行带 --final 的完整官方测试。" if plan['split'] != 'official_test' else "本次 official_test 计划已在预测前写入 evaluation_plan.json；所有选择必须保持冻结。"}
GenImage/MIRAGE 等跨数据集挑战尚未执行。F06 保持可选：没有第 2 天 PaddleMIX CLIP 实际加载成功且 P0 无阻塞的证据，不启动该分支。

## 图表与相关工作

![退化条件准确率](corruption_accuracy.png)

![训练曲线](training_curves.png)

![干净图像混淆矩阵](confusion_matrices.png)

论文依据与本文改动的边界见仓库 `docs/related_work.md`：CNNSpot（CVPR 2020）提供 JPEG/Blur 思路，
CIFAKE（IEEE Access 2024）说明数据边界，UnivFD（CVPR 2023）支持可选 CLIP 线性探针，
GenImage（NeurIPS 2023）说明跨生成器与退化评测的区分。没有把论文中的成绩当作本项目实测结果。
"""
    (results / "enhancement_analysis.md").write_text(text, encoding="utf-8")
    print(results / "enhancement_analysis.md")


if __name__ == "__main__":
    main()

