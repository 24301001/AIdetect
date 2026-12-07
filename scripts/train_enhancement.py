import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description="Fine tune F04 or F05 with a shared controlled recipe")
    parser.add_argument("--run", required=True, choices=["F04", "F05"])
    parser.add_argument("--config", default="configs/enhancement.yaml")
    parser.add_argument("--manifest", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--zip", help="original 32x32 archive matching prepared manifest")
    source.add_argument("--root", help="root of raw 32x32 files matching prepared manifest")
    parser.add_argument("--output", default="experiments/enhancement")
    parser.add_argument("--device", default="gpu:0")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--train-per-class", type=int)
    parser.add_argument("--val-per-class", type=int)
    args = parser.parse_args()
    from src.train.enhancement import train
    train(args)


if __name__ == "__main__":
    main()

