TinyJudge / B 线数据交付 — MIRAGE 处理后
=======================================

一、包里有什么
--------------
mirage_2200\            2,200 张均衡子集（原图字节，JPEG）
  REAL\  1,100    FAKE\  1,100
  manifest.csv       2,200 行
mirage_224\             12,059 张全量 224 缓存（PNG）
  REAL\  1,391    FAKE\  10,668
mirage_2200_degraded\   子集的退化版本，用于鲁棒性测试
  jpeg70\REAL 1,100  jpeg70\FAKE 1,100
  blur\REAL   1,100  blur\FAKE   1,100
mirage\
  manifest.csv        12,073 行，解包时的全量清单
  manifest_dedup.csv  12,059 行，去重后清单（与 mirage_224 对应）

二、字段
--------
manifest / manifest_dedup：file / label / source / width / height / format / mode / bytes / sha256
mirage_2200\manifest.csv：file / label / source / width / height / sha256（无 format 等冗余列）

label  0 = 真实图，1 = AI 生成图
source 来源缩写，含义：
  IID      真实照片，分布内
  OOD-R    真实照片，分布外
  T2I      文生图模型生成
  RMG      修复/重绘类模型生成
  IP/OP    图生图/其他生成管线
  IE       图像编辑类生成
  PCRMG    带提示控制的修复生成
  TR       纹理/风格迁移类生成
  CB       条件生成
  FS       少样本生成

三、口径
--------
1. 原始解包 12,073 张，按 sha256 去重剔除 14 张（主要在 T2I、IP-OP），余 12,059 张。
2. 均衡子集 2,200 张构成：真实 1,100（IID 550 + OOD-R 550），
   假 1,100（同样两个来源各 550）。原字节复制，不重新编码，不裁不缩。
3. 224 缓存：直接缩放加中心裁到 224 存 PNG，口径与 CIFAKE 那份一致，方便同一套网络直接跑。
4. degraded 只对 2,200 子集做，两种：JPEG 质量 70 重编码、高斯模糊 σ=1.0。
   用来测"图片被压过/被模糊过后模型还剩多少判断力"，属于附加实验。

四、注意（这几条容易被答辩追问）
------------------------------
1. 全量是真 1,391 : 假 10,668，约 1 : 7.7，严重偏假。
   报指标必须用 Macro-F1 和 AUC，直接报 Accuracy 会得到虚高的数字，不能这么写。
2. 这是跨数据集集，跟 CIFAKE 官方 20k 的分数不能混在一起比较，
   只能表述为"在 CIFAKE 上训练、在 MIRAGE 上做泛化观察"。
3. 均衡子集是为对照实验人为抽的，抽完的分布不代表数据集真实分布，
   做统计描述时要说明"这是均衡采样后的子集"。
4. degraded 版本的分数不要当主结果，它是鲁棒性曲线的素材。
5. 许可为 CC BY-NC 4.0，仅限非商业用途，论文里要引用 MIRAGE 原文。
