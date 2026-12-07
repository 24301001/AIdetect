# PaddleClas source attribution

Original project: PaddlePaddle/PaddleClas, Apache License 2.0.

Retrieved from release/2.6 at tree commit `202ac79a99aa368f2c95cb1871bbc11574f685da`.
Original file: `ppcls/arch/backbone/legendary_models/resnet.py`.
Git blob: `e38206ee4047f6951372b7850aeb85ea51555242`.

`resnet_original.py` is an unmodified copy retained as provenance. It is not
imported by the training pipeline. `LICENSE` is the original Apache-2.0 text.

`src/models/strong.py` adapts the ResNet50_vd classification path with matching
stem/block/head state-dictionary names. Changes: ordinary `nn.Layer` replaces
Theseus hooks; only depth 50 / version vd / NCHW / ConvBN is retained; Paddle
adaptive average pooling replaces the multi-device wrapper; unused variants,
feature hooks and download helpers are omitted; a strict local-checkpoint loader
skips only the ImageNet FC layer for the two-class task.

Copyright (c) 2021 PaddlePaddle Authors. Changes for TinyJudge, 2026.

