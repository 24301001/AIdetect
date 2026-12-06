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

The same dataset and both model files are also stored in GitHub LFS under `artifacts/hpdps/` on branch `codex/clip-hpdps4` (4 objects, about 994 MB uploaded). To retrieve them after cloning, install Git LFS and run `git lfs pull`.

## GPU runtime

HPDPS-4 has two NVIDIA H100 PCIe GPUs (compute capability 9.0). PaddlePaddle 2.6.2 from PyPI detects the GPUs but its CUDA kernels do not support this H100; a CLIP GPU forward failed with `cudaErrorNoKernelImageForDevice`. The working environment is `/home/czc/tinyjudge-clip/.venv-h100`, using the official PaddlePaddle GPU 3.3.0 CUDA 13.0 wheel and CUDA runtime dependencies. The CPU environment and older `.venv-gpu` remain separate.

The node can reach PyPI and the Paddle BCE object-storage host, but the official `www.paddlepaddle.org.cn/packages/stable/cu130/` index endpoint times out. The wheel was downloaded directly from Paddle's official BCE object storage URL.

## Experiment launch

Start a fresh one-epoch C1–C9 queue from the remote project directory:

```bash
cd /home/czc/tinyjudge-clip/code
.venv-h100/bin/python scripts/clip/run_queue.py \
  --dataset /home/czc/tinyjudge-clip/assets/data/cifake \
  --pretrained /home/czc/tinyjudge-clip/assets/models/clip-vit-base-patch16.pdparams \
  --output /home/czc/tinyjudge-clip/runs/cifake-c1-c9 \
  --device gpu:0 --epochs 1
```

The completed queue writes per-experiment configs, deterministic sample manifests, checkpoints, and `queue-status.yaml` beneath `/home/czc/tinyjudge-clip/runs/cifake-c1-c9`. C1–C9 each completed one epoch on GPU 0. See [HPDPS_C1_C9_SMOKE.md](HPDPS_C1_C9_SMOKE.md) for the observed validation AUROC. These runs are a migration smoke queue, not final reported results; set the intended epoch count and evaluation protocol before formal experiments.

## Backup state

- Local Git branch `codex/clip-hpdps4` contains the CLIP migration implementation and result record.
- GitHub backup branch: `https://github.com/24301001/AIdetect/tree/codex/clip-hpdps4`. It is not merged into `main`.
- Remote source and documentation are synchronized in `/home/czc/tinyjudge-clip/code`; data, model, runtime, and run outputs remain on the HPDPS node as well as being available from GitHub LFS.
- The local `.venv312/` directory is untracked and is not part of the source backup.
