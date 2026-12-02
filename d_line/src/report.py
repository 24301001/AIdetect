"""Generate D-line Markdown analysis from the actual experiment outputs."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .common import EXPERIMENTS_DIR, RESULTS_DIR, write_json

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
DOCS.mkdir(parents=True, exist_ok=True)


def read_hpo() -> list[dict[str, str]]:
    with (RESULTS_DIR / "hpo.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def pct(v: str | float, digits: int = 2) -> str:
    return f"{float(v) * 100:.{digits}f}%"


def delta(a: float, b: float) -> str:
    d = (float(a) - float(b)) * 100
    return f"{d:+.2f} pp"


def md_table(rows: list[dict[str, str]]) -> str:
    lines = [
        "| Run | 变量 | Optimizer | LR | Batch | WD | LS | Scheduler | Aug | Val Acc | Val F1 | Val AUC |",
        "|---|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['run_id']} | {r.get('variable', '')} | {r['optimizer']} | {r['lr']} | {r['batch_size']} | "
            f"{r['weight_decay']} | {r['label_smoothing']} | {r['scheduler']} | {r['augmentation']} | "
            f"{pct(r['val_acc'])} | {pct(r['val_f1'])} | {pct(r['val_auc'])} |"
        )
    return "\n".join(lines)


def main() -> None:
    rows = read_hpo()
    by_id = {r["run_id"]: r for r in rows}
    best = max(rows, key=lambda r: (float(r["val_f1"]), float(r["val_acc"])))
    base = by_id["M00"]

    f03 = json.loads((EXPERIMENTS_DIR / "F03" / "summary.json").read_text(encoding="utf-8"))
    f03_val = f03["best_val"]
    latency_path = RESULTS_DIR / "latency.json"
    latency = json.loads(latency_path.read_text(encoding="utf-8")) if latency_path.exists() else {}

    def cmp_line(label: str, run_id: str) -> str:
        r = by_id[run_id]
        return (
            f"- **{label}**：{run_id} 的 val F1 为 {pct(r['val_f1'])}，"
            f"相对 M00 的 {pct(base['val_f1'])} 为 {delta(r['val_f1'], base['val_f1'])}；"
            f"val Acc 为 {pct(r['val_acc'])}，相对 M00 为 {delta(r['val_acc'], base['val_acc'])}。"
        )

    lines = [
        "# D 线调参分析（MobileNetV3-Small）",
        "",
        "> 本文件由 `src/report.py` 根据 `results/hpo.csv` 和 `experiments/F03/summary.json` 自动生成。",
        "",
        "## 1. 实验口径",
        "",
        "- 模型：PaddlePaddle `paddle.vision.models.mobilenet_v3_small`，ImageNet 预训练，2 类输出。",
        "- 数据：CIFAKE 224，`train` 固定平衡子集 2,000 张（每类 1,000），`val_select` 固定平衡子集 800 张（每类 400）。",
        "- 输入：160×160；缓存 176×176 后随机裁到 160（CPU 复现预算所限，官方配置为 224）。",
        "- 选优：只看 `val_select` 的 F1/Accuracy；未使用 `val_calib`、`val_policy`、`official_test`。",
        "- 每个 run 独立初始化、独立训练，不从上一组实验续训。",
        "",
        "## 2. 12 组结果",
        "",
        md_table(rows),
        "",
        "## 3. 有数值依据的观察",
        "",
        f"1. **最佳配置是 {best['run_id']}**：val F1 = {pct(best['val_f1'])}，val Acc = {pct(best['val_acc'])}，"
        f"val AUC = {pct(best['val_auc'])}；相对 M00 的 F1 {delta(best['val_f1'], base['val_f1'])}。",
        f"2. **学习率影响**：M01（1e-4）的 F1 为 {pct(by_id['M01']['val_f1'])}，M02（1e-3）为 {pct(by_id['M02']['val_f1'])}；"
        f"基准 3e-4 为 {pct(base['val_f1'])}。在这组小预算子集上，"
        + ("较高学习率更好。" if float(by_id['M02']['val_f1']) > float(base['val_f1']) else "没有证据表明更高学习率更好，需在完整数据上复核。"),
        f"3. **优化器影响**：M03（Adam）F1 = {pct(by_id['M03']['val_f1'])}，M04（SGD）F1 = {pct(by_id['M04']['val_f1'])}；"
        f"AdamW 基准为 {pct(base['val_f1'])}。",
        f"4. **Batch 影响**：M07（BS=16）F1 = {pct(by_id['M07']['val_f1'])}，M08（BS=64）F1 = {pct(by_id['M08']['val_f1'])}；"
        f"基准 BS=32 为 {pct(base['val_f1'])}。小 batch 往往带来更多更新步数，但 CPU 训练时间也更高。",
        f"5. **正则/损失影响**：M05（WD=0）F1 = {pct(by_id['M05']['val_f1'])}，M06（WD=1e-2）F1 = {pct(by_id['M06']['val_f1'])}，"
        f"M09（LS=0.05）F1 = {pct(by_id['M09']['val_f1'])}；基准为 {pct(base['val_f1'])}。",
        f"6. **调度/增强影响**：M10（Cosine）F1 = {pct(by_id['M10']['val_f1'])}，M11（ColorJitter）F1 = {pct(by_id['M11']['val_f1'])}；"
        f"基准为 {pct(base['val_f1'])}。",
        "",
        "## 4. F03 最终轻量模型",
        "",
        f"- 配置来源：{best['run_id']}；训练集扩大到每类 3,000（6,000 张），训练 4 epochs。",
        f"- Val Accuracy：{pct(f03_val['accuracy'])}",
        f"- Val Precision：{pct(f03_val['precision'])}",
        f"- Val Recall：{pct(f03_val['recall'])}",
        f"- Val F1：{pct(f03_val['f1'])}",
        f"- Val AUC：{pct(f03_val['auc'])}",
        f"- 参数量：{f03['parameters']:,}；FP32 模型大小：{f03['parameter_size_mb_fp32']:.2f} MB。",
    ]
    if latency:
        lines.append(
            f"- CPU 单图 P50 延迟：{latency['latency_ms_p50']:.2f} ms（输入 {latency['input_size']}，batch=1，{latency['device']}）。"
        )
    lines += [
        "",
        "## 5. 结论与边界",
        "",
        "- 12 组实验全部为同一 MobileNetV3-Small 的单因素对比；M00 是基准，M11 只额外加 ColorJitter。",
        "- 这是 CPU 降预算复现：2,000/800 子集、160 输入、2 epochs；不能把它冒充 80k 全量、224 输入的最终课堂成绩。",
        "- 迁移到 AI Studio GPU 时，把 `input_size` 改为 224、`train_per_class` 改为全量或更大子集、`epochs` 增加，"
        "并保持同一 `val_select` 与同一 seed，即可得到正式版结果。",
        "",
    ]
    (ROOT / "tuning_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(RESULTS_DIR / "report_inputs.json", {"best": best, "f03": f03, "latency": latency})

    # A compact section that A can paste into the group report.
    section = [
        "# D. 轻量模型与 12 次调参",
        "",
        "## D.1 任务与模型",
        "",
        "D 线负责 F03：MobileNetV3-Small。选择它的原因是深度可分离卷积、倒残差、SE 与 h-swish 带来的低参数量，"
        "适合与 VGG16、ResNet18 做“参数少是否仍能保持准确率”的对照。",
        "",
        "## D.2 调参设计",
        "",
        "在固定 `train` 子集与固定 `val_select` 上执行 M00–M11，每次只改变一个主因素：学习率、优化器、"
        "weight decay、batch size、label smoothing、学习率调度和 ColorJitter。所有 run 独立初始化，选优只看 `val_select`。",
        "",
        "## D.3 结果",
        "",
        md_table(rows),
        "",
        f"最佳 run 为 **{best['run_id']}**，val F1 = **{pct(best['val_f1'])}**，val Acc = **{pct(best['val_acc'])}**。"
        f"最终 F03 在 6,000 张训练子集上重训后，val F1 = **{pct(f03_val['f1'])}**，val Acc = **{pct(f03_val['accuracy'])}**。",
        "",
        "## D.4 图表",
        "",
        "- `figures/hpo_comparison.png`：12 组调参对比",
        "- `figures/training_curves.png`：F03 loss/accuracy 曲线",
        "- `figures/confusion_matrix.png`：F03 混淆矩阵",
        "- `figures/pr_curve.png`：F03 PR 曲线",
        "- `figures/predictions/`：样例预测图",
        "",
        "## D.5 局限",
        "",
        "当前结果来自 CPU 降预算复现：M00–M11 为 160 输入、2,000/800 子集、2 epochs；"
        "F03 为 160 输入、6,000/1,600 子集、4 epochs。正式提交前应在 AI Studio GPU 上"
        "以 224 输入、完整 `train` 和相同 `val_select` 重跑；本仓库的配置和脚本可直接复用。",
        "",
    ]
    (DOCS / "D_section.md").write_text("\n".join(section) + "\n", encoding="utf-8")
    print("wrote tuning_analysis.md and docs/D_section.md")


if __name__ == "__main__":
    main()
