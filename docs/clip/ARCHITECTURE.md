# TinyJudge CLIP 架构

检测器遵循 `images [B,3,224,224] -> logits [B,2]`，类别 REAL=0、FAKE=1。骨干由 16×16 patch embedding、CLS/位置嵌入、12 个宽度 768 的 Transformer block 和 512 维投影组成。可返回归一化图像投影 `[B,512]` 或 12 层 CLS `[B,12,768]`。

Linear/MLP Probe 使用冻结投影。Layer-wise Probe、Mean Fusion 和 RINE 使用中间 CLS 特征。RINEHead 对每层独立投影，并使用每层每通道权重 softmax 融合。该版本是依据中间层重要性思想的工程适配，权重参数化尚未与论文官方实现逐项核对。

Adapter 在指定 Transformer Block 输出后执行 `x + Up(GELU(Down(x)))`，Up 零初始化。temperature scaling、校准与拒识由系统其他模块负责。
