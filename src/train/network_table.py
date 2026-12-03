"""TinyJudge C 任务：模型结构对照表（network_table 交付物）。

输出：
1. paddle.summary 的逐层表格（.txt），含每层类型/输出形状/参数量
2. 自制逐层 CSV（路径、类名、本层直属参数量、卷积/全连接属性），
   便于写进报告三线表，也用于答辩讲解 VGG/ResNet 结构差异

用法（项目根目录）：
    python src/train/network_table.py                 # F02 / F01_VGG11 / F01 全部
    python src/train/network_table.py F02             # 指定模型
"""
import csv
import io
import os
import sys
import contextlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paddle

from models.classic import build_model, count_params


def descendant_param_ids(layer):
    """所有子层（不含自身）的参数 id 集合。"""
    ids = set()
    for child in layer.sublayers():
        for p in child.parameters():
            ids.add(id(p))
    return ids


def layer_rows(model):
    """逐层展开结构树，返回行 dict 列表。

    每行的 params 只统计“直属参数”（不含子层），与 paddle.summary 口径一致。
    """
    rows = []

    def walk(layer, prefix=""):
        descendant_ids = descendant_param_ids(layer)
        own = sum(int(p.numel()) for p in layer.parameters() if id(p) not in descendant_ids)
        extras = []
        for attr in ("kernel_size", "stride", "padding", "out_features", "num_embeddings"):
            value = getattr(layer, attr, None)
            if value is not None and not callable(value):
                extras.append(f"{attr}={value}")
        rows.append({
            "path": prefix or layer.__class__.__name__,
            "class": layer.__class__.__name__,
            "params": own,
            "extra": " ".join(extras),
        })
        for name, child in layer._sub_layers.items():
            walk(child, prefix=f"{prefix}.{name}" if prefix else name)

    walk(model)
    return rows


def build_table(model_id, input_size=224, out_dir=None):
    model = build_model(model_id, num_classes=2)
    total = count_params(model)
    print(f"\n=== {model_id}: {total:,} parameters ===")

    rows = layer_rows(model)

    # paddle.summary 逐层表（输出形状信息更全）；失败时降级用自制行
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            summary = paddle.summary(model, (1, 3, input_size, input_size))
        text = buf.getvalue().strip() or str(summary)
    except Exception as e:
        text = f"(paddle.summary unavailable: {e})\n" + "\n".join(
            f"{r['path']}  {r['class']}  params={r['params']}  {r['extra']}"
            for r in rows
        )

    print(text)

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        txt_path = os.path.join(out_dir, f"network_table_{model_id}.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(f"model_id: {model_id}\ntotal_params: {total}\n")
            f.write(f"input_size: (1, 3, {input_size}, {input_size})\n\n")
            f.write(text)
        csv_path = os.path.join(out_dir, f"network_table_{model_id}.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["path", "class", "params", "extra"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"saved: {txt_path}")
        print(f"saved: {csv_path}")
    return total


def main():
    targets = sys.argv[1:] or ["F02", "F01_VGG11", "F01"]
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out_dir = os.path.join(root, "artifacts", "network_tables")
    for model_id in targets:
        build_table(model_id, input_size=224, out_dir=out_dir)


if __name__ == "__main__":
    main()
