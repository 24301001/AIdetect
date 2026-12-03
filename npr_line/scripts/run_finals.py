"""Train all 4 full-budget final NPR models, evaluate on Official Test + MIRAGE, and plot figures.

Uses isolated subprocesses per train/eval stage so GPU VRAM is 100% reclaimed between runs.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.aggregate import FINAL_IDS, aggregate_final_evals, aggregate_hpo
from src.common import PROJECT_ROOT
from src.figures import generate_all_figures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--force-eval", action="store_true")
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()

    if not (PROJECT_ROOT / "configs" / "F_NPR_Best.yaml").is_file():
        aggregate_hpo()

    fids = args.only if args.only else FINAL_IDS
    for fid in fids:
        cfg_path = PROJECT_ROOT / "configs" / f"{fid}.yaml"
        out_dir = PROJECT_ROOT / "experiments" / fid
        if not args.force_train and (out_dir / "summary.json").is_file() and (out_dir / "best.pdparams").is_file():
            print(f"[SKIP TRAIN] {fid} already trained.", flush=True)
        else:
            cmd = [sys.executable, "-m", "src.train", "--config", str(cfg_path), "--out-dir", str(out_dir)]
            print(f"\n>>> Launching isolated train subprocess for {fid}", flush=True)
            res = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
            if res.returncode != 0:
                raise RuntimeError(f"Training {fid} failed with exit code {res.returncode}")

        eval_path = PROJECT_ROOT / "results" / f"eval_{fid}.json"
        if not args.force_eval and eval_path.is_file():
            print(f"[SKIP EVAL] {fid} already evaluated.", flush=True)
        else:
            cmd = [sys.executable, "-m", "src.evaluate", "--run-id", fid, "--run-dir", str(out_dir)]
            print(f"\n>>> Launching isolated eval subprocess for {fid}", flush=True)
            res = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
            if res.returncode != 0:
                raise RuntimeError(f"Evaluating {fid} failed with exit code {res.returncode}")

    aggregate_final_evals()
    generate_all_figures()


if __name__ == "__main__":
    main()
