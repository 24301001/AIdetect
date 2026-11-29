原始未处理数据集
================

本页对应草稿 Release“基础数据集收集+处理x2”中的 CIFAKE_raw.zip 与 MIRAGE_raw.zip。
这两个包只做原始文件归档，没有缩放、裁剪、去重或数据增强。

一、CIFAKE_raw.zip
-----------------
- 120,000 张 32×32 三通道 JPG，保留原始图像字节。
- train：100,000 张，REAL / FAKE 各 50,000 张。
- test：20,000 张，REAL / FAKE 各 10,000 张。
- 压缩包内路径为 train/REAL、train/FAKE、test/REAL、test/FAKE。
- 数据来自镜像还原，文件名按序号重新编号；未保留 Kaggle 原始文件名。
- ZIP 已通过完整 CRC 校验。

二、MIRAGE_raw.zip
-----------------
- 12,073 张原始 JPEG，保留去重前的全部图像字节。
- REAL：1,391 张；FAKE：10,682 张。
- 图像保留原始分辨率，不统一缩放到 224。
- 压缩包内 images/ 含 12,059 张，duplicates/ 含被后续处理剔除的 14 张重复图。
- manifest.csv 是 12,073 行的解包全量清单，记录路径、标签、来源、尺寸、格式和 SHA-256。
- ZIP 已通过完整 CRC 校验。

三、校验与还原
-------------
- RAW_SHA256SUMS.txt 记录两个原始压缩包的 SHA-256。
- 两个包均小于 GitHub 单文件上限，无需拆分。
- MIRAGE 许可为 CC BY-NC 4.0，仅限非商业用途，论文需引用 MIRAGE 原文。
