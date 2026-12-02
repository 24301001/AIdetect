# 数据说明

CIFAKE 224 约 3.4 GB，不提交到 GitHub。请从课程数据交付包获取，并保持以下结构：

```text
CIFAKE/
  cifake/
    manifest.csv
    duplicates.csv
  cifake_224/
    train/{REAL,FAKE}/*.png
    val_select/{REAL,FAKE}/*.png
    val_calib/{REAL,FAKE}/*.png
    val_policy/{REAL,FAKE}/*.png
    official_test/{REAL,FAKE}/*.png
```

运行时用环境变量指定数据目录：

```powershell
$env:TINYJUDGE_CIFAKE_DIR = "D:\path\to\CIFAKE"
```

代码会按 `split + label + basename` 解析图片，不能直接使用 manifest 的 `file` 字段
（B 的 manifest 仍写 `cifake/train/...jpg`，实际是 `cifake_224/{split}/...png`）。
