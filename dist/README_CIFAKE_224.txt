TinyJudge / B 线数据交付 — CIFAKE 224 裁剪版
==========================================

一、包里有什么
--------------
cifake_224\
  train\          REAL 40,000  FAKE 38,961   共 78,961
  val_select\     REAL  5,000  FAKE  4,870   共  9,870
  val_calib\      REAL  2,500  FAKE  2,435   共  4,935
  val_policy\     REAL  2,500  FAKE  2,436   共  4,936
  official_test\  REAL 10,000  FAKE 10,000   共 20,000
cifake\
  manifest.csv    118,702 行，五个 split 的索引
  duplicates.csv    1,298 行，被剔除的重复图

图片格式：PNG，224x224，三通道 RGB。文件名沿用原始 jpg 的序号（0.png 对应原 0.jpg）。

二、manifest.csv 字段
---------------------
file     相对路径，如 cifake/train/REAL/0.jpg（原始文件名，对应同序号 png）
label    0 = 真实图，1 = AI 生成图
split    train / val_select / val_calib / val_policy / official_test
source   real / fake（与 label 一致，冗余字段方便核对）
width    32（原图尺寸）
height   32
sha256   原图字节哈希，用于查重与追源

duplicates.csv 字段：file / label / reason / sha256
reason 只有两类：与官方测试集重复（378 条），其余 920 条为 reason 列直接写了保留方的路径，
表示该图与训练池里另一张图字节完全相同，被剔除。

三、划分口径
------------
1. 官方 test 的 20,000 张原样保留，没有参与任何删除。它内部有 38 张自身重复，只记录不删，
   保证"20k 封存"这件事不被打折。
2. 训练池 = 原 train 的 10 万张，先按 sha256 去重，并剔除与官方测试集撞图的 378 张，
   再按类别按 80 / 10 / 5 / 5 切到 train、val_select、val_calib、val_policy。
3. 因此训练侧假图比真图少约 2%：去重时假图重复更多。这是数据本身的分布，
   不是切分 bug。训练时按 batch 内比例采样或加类别权重即可。
4. val 三份用途不要互换：val_select 选模型/早停，val_calib 拟合决策阈值（校准），
   val_policy 评估复核策略。互换会造成口径泄漏。
5. official_test 只在最终报分时用一次，不要拿来调参。

四、224 是怎么来的（写报告时必须交代）
--------------------------------------
32×32 → 双三次插值放大到 256 → 中心裁 224 → 存 PNG。
信息量没有增加，模型看到的仍是模糊放大的小图。不要对外宣称"高分辨率数据"。
选 PNG 是为了避免二次 JPEG 压缩改变检测线索（JPEG 重编码会抹掉频域伪影）。

五、和其他包的关系
------------------
本包是"原图版"，验证和测试只能用这一份。
TinyJudge_CIFAKE_224_aug.zip 是训练集的增强版，只用于训练，别混进验证/测试。
