import hashlib
import sys
from pathlib import Path

CHUNK_SIZE = 8 * 1024 * 1024
ARCHIVES = (
    ("TinyJudge_CIFAKE_224.zip", 2),
    ("TinyJudge_CIFAKE_224_aug.zip", 2),
    ("TinyJudge_MIRAGE_processed.zip", 1),
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_hashes(directory):
    checksums = directory / "SHA256SUMS.txt"
    result = {}
    for line in checksums.read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        result[name.strip()] = digest
    return result


def reassemble(directory, name, part_count, expected):
    target = directory / name
    if target.exists():
        if sha256(target) == expected:
            print(f"OK {name}")
            return
        raise RuntimeError(f"Existing file has a different hash: {target}")

    parts = [directory / f"{name}.part{i}of{part_count}" for i in range(1, part_count + 1)]
    missing = [str(path.name) for path in parts if not path.is_file()]
    if missing:
        raise RuntimeError(f"Missing parts for {name}: {', '.join(missing)}")

    digest = hashlib.sha256()
    total = 0
    with target.open("xb") as output:
        for part in parts:
            with part.open("rb") as stream:
                for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
                    output.write(chunk)
                    digest.update(chunk)
                    total += len(chunk)
            print(f"Read {part.name}: {part.stat().st_size:,} bytes")

    actual = digest.hexdigest()
    if actual != expected:
        target.unlink()
        raise RuntimeError(f"Hash mismatch for {name}: expected {expected}, got {actual}")
    print(f"OK {name}: {total:,} bytes, sha256={actual}")


def main():
    directory = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent
    expected = expected_hashes(directory)
    for name, part_count in ARCHIVES:
        reassemble(directory, name, part_count, expected[name])


if __name__ == "__main__":
    main()
