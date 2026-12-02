"""Reproduce the D-line pipeline from the project root.

Usage:
    python scripts/run_all.py            # all 12 runs + F03 + figures + report
    python scripts/run_all.py --skip-m   # reuse existing M00-M11, only F03
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(module: str, *args: str) -> None:
    cmd = [PY, "-m", module, *args]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-m", action="store_true")
    args = parser.parse_args()

    env = os.environ.copy()
    env.setdefault("USERPROFILE", str(ROOT.parent / ".paddlehome"))
    env.setdefault("HOME", str(ROOT.parent / ".paddlehome"))
    env.setdefault("OMP_NUM_THREADS", "20")
    os.environ.update(env)

    if not args.skip_m:
        for i in range(12):
            run("src.train", "--config", f"configs/M{i:02d}.yaml")

    run("src.aggregate")
    run("src.train", "--config", "configs/F03.yaml")
    run("src.figures")
    run("src.report")


if __name__ == "__main__":
    main()
