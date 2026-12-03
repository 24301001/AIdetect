"""Run all 13 HPO & ablation experiments (N00–N12) sequentially with auto-resume.

Each run executes in a fresh subprocess so Windows WDDM GPU VRAM is 100% reclaimed
between runs (preventing cross-run memory fragmentation or VRAM-to-RAM spillover).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.aggregate import aggregate_hpo
from src.common import PROJECT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Re-run even if summary.json exists.")
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset of run IDs, e.g. N05 N11")
    args = parser.parse_args()

    run_ids = args.only if args.only else [f"N{i:02d}" for i in range(13)]
    for rid in run_ids:
        cfg_path = PROJECT_ROOT / "configs" / f"{rid}.yaml"
        out_dir = PROJECT_ROOT / "experiments" / rid
        if not args.force and (out_dir / "summary.json").is_file() and (out_dir / "best.pdparams").is_file():
            print(f"[SKIP] {rid} already completed ({out_dir / 'summary.json'})", flush=True)
            continue
        cmd = [sys.executable, "-m", "src.train", "--config", str(cfg_path), "--out-dir", str(out_dir)]
        print(f"\n>>> Launching isolated subprocess for {rid}: {' '.join(cmd)}", flush=True)
        res = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
        if res.returncode != 0:
            raise RuntimeError(f"Run {rid} failed with exit code {res.returncode}")

    aggregate_hpo()


if __name__ == "__main__":
    main()
