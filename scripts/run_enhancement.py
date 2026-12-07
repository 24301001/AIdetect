"""Run F04, F05 and their comparison sequentially on one GPU."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiment_io import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--manifest", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--zip")
    source.add_argument("--root")
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default="configs/enhancement.yaml")
    parser.add_argument("--device", default="gpu:0")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--train-per-class", type=int, default=128)
    parser.add_argument("--val-per-class", type=int, default=64)
    parser.add_argument("--timeout", type=int, default=28800, help="hard timeout in seconds per command")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("choose a new run directory; existing experiments are preserved")
    output.mkdir(parents=True, exist_ok=True)
    commands = []
    for run in ("F04", "F05"):
        command = [sys.executable, "-u", "scripts/train_enhancement.py", "--run", run,
            "--config", args.config, "--manifest", args.manifest,
            "--zip" if args.zip else "--root", args.zip or args.root,
            "--output", str(output / "runs"), "--device", args.device,
            "--batch-size", str(args.batch_size)]
        if args.epochs is not None or args.mode == "pilot":
            command += ["--epochs", str(args.epochs if args.epochs is not None else 1)]
        if args.mode == "pilot":
            command += ["--train-per-class", str(args.train_per_class), "--val-per-class", str(args.val_per_class)]
        commands.append(command)
    command = [sys.executable, "-u", "scripts/evaluate_enhancement.py", "--runs-root", str(output / "runs"),
        "--output", str(output / "results"), "--device", args.device, "--batch-size", str(args.batch_size)]
    if args.mode == "pilot":
        command += ["--per-class", str(args.val_per_class)]
    commands.append(command)
    commands.append([sys.executable, "scripts/analyze_enhancement.py", "--results", str(output / "results")])
    write_json(output / "commands.json", commands)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    for i, command in enumerate(commands):
        print(f"[{i+1}/{len(commands)}] {' '.join(command)}", flush=True)
        with (output / f"step_{i+1}.log").open("w", encoding="utf-8") as log:
            try:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                               timeout=args.timeout, check=True)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                write_json(output / "pipeline_status.json", {"status": "failed", "step": i+1, "error": str(error)})
                raise
    write_json(output / "pipeline_status.json", {"status": "completed", "mode": args.mode})
    print(f"Completed. See {output / 'results' / 'enhancement_analysis.md'}", flush=True)


if __name__ == "__main__":
    main()

