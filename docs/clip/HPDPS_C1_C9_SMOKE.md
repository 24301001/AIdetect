# HPDPS C1–C9 Migration Smoke Results

All nine configurations completed one epoch on HPDPS-4 GPU 0 (NVIDIA H100 PCIe, PaddlePaddle 3.3.0, CUDA runtime 13.0). Each run used the same deterministic balanced CIFAKE subset: 1,024 training images per class and 256 validation images per class. The queue exit code was 0.

| Config | Validation AUROC |
|---|---:|
| C1 linear | 0.8655 |
| C2 MLP | 0.9250 |
| C3 layerwise | 0.8737 |
| C4 mean fusion | 0.9400 |
| C5 RINE | 0.9874 |
| C6 RINE + SupCon | 0.9881 |
| C7 adapter | 0.9586 |
| C8 partial fine-tune | 0.9793 |
| C9 full fine-tune | 0.9807 |

Run artifacts are on the HPDPS node at `/home/czc/tinyjudge-clip/runs/cifake-c1-c9/`, including each config, sample manifest, checkpoint, and the final `queue-status.yaml`.

These figures are migration smoke results only. Each model trained for one epoch on a balanced 2,048-image subset and was evaluated on 512 images; they do not establish full-dataset performance, convergence, robustness, or a reliable ranking among configurations. Use the recorded per-run artifacts and a predeclared formal protocol for follow-up experiments.
