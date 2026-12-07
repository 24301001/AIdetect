"""Audit raw CIFAKE ZIP; map the team's authoritative split by original SHA256.

Without --team-manifest, builds an explicitly provisional deduplicated split.
Never changes or extracts the original image archive.
"""
import argparse
from collections import Counter, defaultdict, deque
import csv
import hashlib
from io import BytesIO
from pathlib import Path
import random
import sys
from zipfile import ZipFile

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiment_io import file_hash, write_csv, write_json
from src.data.enhancement_data import SPLITS

FIELDS = ["sample_id", "path", "label", "source", "generator", "split", "sha256", "team_path"]


def scan_zip(path):
    records = []
    with ZipFile(path) as archive:
        for info in sorted(archive.infolist(), key=lambda i: i.filename):
            parts = info.filename.replace("\\", "/").split("/")
            if info.is_dir() or len(parts) < 3 or parts[-2] not in ("REAL", "FAKE"):
                continue
            if parts[-3] not in ("train", "test"):
                continue
            content = archive.read(info)
            with Image.open(BytesIO(content)) as image:
                image.load()  # Reject corrupt images; do not silently drop data.
                if image.size != (32, 32):
                    raise ValueError(f"expected raw 32x32 CIFAKE: {info.filename}: {image.size}")
            label = int(parts[-2] == "FAKE")
            records.append({"path": info.filename, "label": label,
                "origin": parts[-3], "sha256": hashlib.sha256(content).hexdigest()})
            if len(records) % 20000 == 0:
                print(f"Audited {len(records):,} raw images", flush=True)
    if not records:
        raise ValueError("no CIFAKE images found")
    return records


def record(raw, split, team_path="", sample_id=None):
    return {"sample_id": sample_id or hashlib.sha256((team_path or raw["path"]).encode()).hexdigest()[:24],
        "path": raw["path"], "label": raw["label"], "source": "CIFAKE",
        "generator": "SD1.4" if raw["label"] else "CIFAR10",
        "split": split, "sha256": raw["sha256"], "team_path": team_path}


def map_team(records, manifest):
    buckets = defaultdict(deque)
    for r in records:
        buckets[(r["origin"], r["label"], r["sha256"])].append(r)
    result = []
    with Path(manifest).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            split = row["split"].lower().replace("-", "_")
            if split not in SPLITS:
                raise ValueError(f"unrecognized team split: {split}")
            key = ("test" if split == "official_test" else "train", int(row["label"]), row["sha256"])
            if not buckets[key]:
                raise ValueError(f"team sample absent in local raw ZIP: {row}")
            raw = buckets[key].popleft()
            result.append(record(raw, split, row.get("path") or row.get("file", ""), row.get("sample_id")))
    return result


def provisional_split(records, seed):
    test = [r for r in records if r["origin"] == "test"]
    seen = {r["sha256"] for r in test}
    retained, removed = [], []
    for row in records:
        if row["origin"] == "train":
            if row["sha256"] in seen:
                removed.append(row)
            else:
                retained.append(row)
                seen.add(row["sha256"])
    result = [record(r, "official_test") for r in test]
    for label in (0, 1):
        pool = [r for r in retained if r["label"] == label]
        random.Random(seed + label).shuffle(pool)
        n = len(pool)
        edges = (0, int(n * .8), int(n * .9), int(n * .95), n)
        for split, a, b in zip(SPLITS[:4], edges, edges[1:]):
            result.extend(record(r, split) for r in pool[a:b])
    return result, removed


def audit_splits(rows):
    split_hashes = defaultdict(set)
    labels = {}
    for row in rows:
        if row["sha256"] in labels and labels[row["sha256"]] != row["label"]:
            raise ValueError("same image bytes carry contradictory labels")
        labels[row["sha256"]] = row["label"]
        split_hashes[row["sha256"]].add(row["split"])
    overlaps = {h: sorted(s) for h, s in split_hashes.items() if len(s) > 1}
    if overlaps:
        raise ValueError(f"cross-split byte duplicates: {list(overlaps.items())[:3]}")
    counts = Counter((r["split"], r["label"]) for r in rows)
    return {s: {"REAL": counts[s, 0], "FAKE": counts[s, 1]} for s in SPLITS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", required=True)
    parser.add_argument("--team-manifest")
    parser.add_argument("--output", default="data/local/cifake")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = Path(args.output)
    if (output / "manifest.csv").exists():
        raise FileExistsError("manifest already exists; choose another output to preserve provenance")
    records = scan_zip(args.zip)
    if args.team_manifest:
        rows, removed = map_team(records, args.team_manifest), []
    else:
        rows, removed = provisional_split(records, args.seed)
    stats = audit_splits(rows)
    rows.sort(key=lambda r: (r["split"], r["label"], r["sample_id"]))
    write_csv(output / "manifest.csv", rows, FIELDS)
    if removed:
        write_csv(output / "removed.csv", removed)
    report = {"zip": str(Path(args.zip).resolve()), "zip_sha256": file_hash(args.zip),
        "raw_images": len(records), "used_images": len(rows), "counts": stats,
        "cross_split_byte_duplicates": 0,
        "official_test_internal_duplicates": sum(
            count - 1 for count in Counter(r["sha256"] for r in rows if r["split"] == "official_test").values()),
        "split_authority": "hjy_team_manifest" if args.team_manifest else "PROVISIONAL_NOT_TEAM_SPLIT",
        "team_manifest_sha256": file_hash(args.team_manifest) if args.team_manifest else None,
        "manifest_sha256": file_hash(output / "manifest.csv"), "seed": args.seed,
        "note": "Exact-byte hash audit does not exclude semantic near duplicates. Official test retained unchanged."}
    write_json(output / "dataset_report.json", report)
    print(stats)
    print(f"Saved {output / 'manifest.csv'} ({report['split_authority']})")


if __name__ == "__main__":
    main()

