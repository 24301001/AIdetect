# HPDPS CLIP Migration Status

## Deployment target

- Node: HPDPS-4 (`10.18.91.4`, SSH port `2133`, through the HPDPS jump host)
- Remote project: `/home/czc/tinyjudge-clip`
- Local branch: `codex/clip-hpdps4`
- Experiment data and model files are stored on the remote node under `assets/`.
- Source files are present in the local Git repository and in the remote `code/` directory.

Do not put SSH credentials in this repository or in experiment logs.

## Remote assets

- CIFAKE Parquet files: `assets/data/cifake/train-00000-of-00001.parquet` and `test-00000-of-00001.parquet`.
- Converted OpenAI CLIP ViT-B/16 checkpoint: `assets/models/clip-vit-base-patch16.pdparams`.
- Original PyTorch checkpoint: `assets/models/clip-vit-base-patch16-pytorch.bin`.
- The conversion maps 200 tensors. A CPU forward pass on the converted checkpoint returned a finite `[1, 512]` embedding.
- The remote CIFAKE loader smoke produced `[2, 3, 224, 224]` image tensors and labels and wrote the deterministic sample manifest.

## GPU runtime blocker

HPDPS-4 has two NVIDIA H100 PCIe GPUs (compute capability 9.0). PaddlePaddle 2.6.2 from PyPI detects the GPUs but its CUDA kernels do not support this H100; the first CLIP GPU forward fails with `cudaErrorNoKernelImageForDevice`. Do not use that environment for experiments.

Paddle's current installation instructions specify `paddlepaddle-gpu==3.3.0` from the CUDA 13.0 wheel index. The node can reach PyPI and the Paddle BCE object-storage host, but the official `www.paddlepaddle.org.cn/packages/stable/cu130/` endpoint times out. No training experiment has completed on GPU yet. The installed Paddle CPU environment has only been used for checkpoint conversion and data-loader smoke work.

## Experiment launch

After installing a Paddle GPU wheel that runs on H100, start the one-epoch C1–C9 queue from the remote project directory:

```bash
cd /home/czc/tinyjudge-clip/code
.venv/bin/python scripts/clip/run_queue.py \
  --dataset /home/czc/tinyjudge-clip/assets/data/cifake \
  --pretrained /home/czc/tinyjudge-clip/assets/models/clip-vit-base-patch16.pdparams \
  --output /home/czc/tinyjudge-clip/runs/cifake-c1-c9 \
  --device gpu:0 --epochs 1
```

The queue writes per-experiment configs, deterministic sample manifests, checkpoints, and `queue-status.yaml` beneath the output directory. It stops at the first failed experiment. These runs are a migration smoke queue, not final reported results; set the intended epoch count and evaluation protocol before formal experiments.

## Backup state

- Local working tree and Git repository contain commits through `869926f` (`feat: add HF CLIP checkpoint conversion`).
- Remote source archive and expanded source were updated through that commit.
- The GitHub `origin` push was rejected by the automatic approval review because the external destination was not verified and the action needed explicit authorization. No code was pushed to `origin`.
- The local `.venv312/` directory is untracked and is not part of the source backup.
