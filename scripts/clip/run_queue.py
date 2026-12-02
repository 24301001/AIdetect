"""Run one reproducible CIFAKE epoch for each configured C1-C9 experiment."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ["linear", "mlp", "layerwise", "mean_fusion", "rine", "rine_supcon",
           "adapter", "partial_finetune", "full_finetune"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--pretrained", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="gpu:0")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--start-at", choices=CONFIGS, default=CONFIGS[0],
                        help="resume at a config name without rerunning earlier experiments")
    args = parser.parse_args()

    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "queue-status.yaml"
    if args.start_at != CONFIGS[0] and status_path.exists():
        statuses = yaml.safe_load(status_path.read_text(encoding="utf-8")) or []
    else:
        statuses = []
    for name in CONFIGS[CONFIGS.index(args.start_at):]:
        run_dir = output / name
        run_dir.mkdir(parents=True, exist_ok=True)
        config = yaml.safe_load((ROOT / "configs" / "clip" / (name + ".yaml")).read_text(encoding="utf-8"))
        config.update({"dataset_path": str(Path(args.dataset).resolve()),
                       "pretrained_path": str(Path(args.pretrained).resolve()),
                       "sample_manifest": str(run_dir / "sample-manifest.json"),
                       "epochs": args.epochs, "device": args.device})
        config_path = run_dir / "config.yaml"
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        command = [sys.executable, str(ROOT / "scripts" / "clip" / "train.py"),
                   "--config", str(config_path), "--dataset-factory",
                   "scripts.clip.cifake_data:build_loaders", "--output", str(run_dir),
                   "--device", args.device]
        started = datetime.now(timezone.utc).isoformat()
        result = subprocess.run(command, cwd=ROOT, check=False)
        statuses = [row for row in statuses if row.get("config") != name]
        statuses.append({"experiment": config.get("id", name), "config": name,
                         "started": started, "returncode": result.returncode,
                         "status": "complete" if result.returncode == 0 else "failed"})
        status_path.write_text(yaml.safe_dump(statuses, sort_keys=False), encoding="utf-8")
        if result.returncode:
            break


if __name__ == "__main__":
    main()
