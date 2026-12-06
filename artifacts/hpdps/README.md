# HPDPS CLIP Experiment Assets

These files are stored with Git LFS in this repository so a clone with Git LFS installed can retrieve them.

## CIFAKE

- `cifake/train-00000-of-00001.parquet`
- `cifake/test-00000-of-00001.parquet`
- Upstream dataset: <https://huggingface.co/datasets/dragonintelligence/CIFAKE-image-dataset>
- The upstream dataset page did not provide an explicit license file or license metadata when these assets were copied. Check the upstream terms before reuse or redistribution.

## CLIP ViT-B/16 weights

- `models/clip-vit-base-patch16-pytorch.bin`: original PyTorch weights.
- `models/clip-vit-base-patch16.pdparams`: PaddlePaddle conversion used by the HPDPS experiments.
- Upstream model: <https://huggingface.co/openai/clip-vit-base-patch16>
- The upstream model card describes research use; consult the upstream terms for permitted use.

## Restore LFS files

Install Git LFS, clone this branch, then run:

```bash
git lfs pull
```
