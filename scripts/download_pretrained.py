"""Download the public PaddleClas ImageNet-1K ResNet50_vd checkpoint."""
import argparse
from pathlib import Path
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiment_io import file_hash, write_json
from http_ranges import read_range, remote_size

URL = "https://paddle-imagenet-models-name.bj.bcebos.com/dygraph/legendary_models/ResNet50_vd_pretrained.pdparams"
SOURCE = "https://github.com/PaddlePaddle/PaddleClas/blob/release/2.6/ppcls/arch/backbone/legendary_models/resnet.py"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/pretrained/ResNet50_vd_pretrained.pdparams")
    parser.add_argument("--sha256", help="optional independently known expected digest")
    parser.add_argument("--workers", type=int, default=4, help="parallel validated range requests")
    args = parser.parse_args()
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    size = remote_size(URL)
    if size < 50 * 1024 * 1024:
        raise ValueError("implausibly small ResNet50 checkpoint")
    if target.exists() and target.stat().st_size != size:
        raise ValueError("existing checkpoint is truncated; preserve/rename it before downloading again")
    if not target.exists():
        temporary = target.with_suffix(".download")
        total = temporary.stat().st_size if temporary.exists() else 0
        if total > size:
            raise ValueError("partial download is larger than remote checkpoint")
        if not 1 <= args.workers <= 8:
            raise ValueError("workers must be between 1 and 8")
        print(f"Remote checkpoint: {size:,} bytes; resuming at {total:,}", flush=True)
        with temporary.open("ab") as out:
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                while total < size:
                    starts = list(range(total, min(size, total + args.workers * 4 * 1024 * 1024), 4 * 1024 * 1024))
                    blocks = executor.map(lambda start: read_range(URL, start, min(4 * 1024 * 1024, size-start), size), starts)
                    for block in blocks:
                        out.write(block)
                        total += len(block)
                    out.flush()
                    print(f"Downloaded {total // (1024 * 1024)} / {size // (1024 * 1024)} MiB", flush=True)
        digest = file_hash(temporary)
        if args.sha256 and digest != args.sha256:
            raise ValueError("pretrained checksum mismatch")
        temporary.replace(target)
    digest = file_hash(target)
    if args.sha256 and digest != args.sha256:
        raise ValueError("existing pretrained checksum mismatch")
    write_json(target.with_suffix(".source.json"), {
        "url": URL, "source": SOURCE, "sha256": digest, "bytes": size,
        "expected_digest_verified": args.sha256 is not None,
        "note": "Downloaded digest records local bytes; upstream does not publish a digest here.",
    })
    print(f"{target}: {target.stat().st_size:,} bytes, SHA256={digest}")


if __name__ == "__main__":
    main()

