"""Package source + pilot evidence; optionally include the two pilot checkpoints."""
import argparse
import os
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiment_io import file_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="output/E_F04_F05_code_and_pilot.zip")
    parser.add_argument("--include-pilot-weights", action="store_true")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    # Anchor before resolve: this host can return a relative path for missing files.
    target = Path(os.path.abspath(project / args.output)).resolve()
    if project not in target.parents:
        raise ValueError("delivery archive must stay within this project")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    paths = []
    for name in ("src", "scripts", "configs", "docs", "tests", "third_party", "dist", "results/pilot_20261201"):
        paths.extend(p for p in (project / name).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    paths.extend(project / n for n in ("README.md", ".gitignore", ".gitattributes", "requirements-enhancement.txt", "requirements-local-tested.txt"))
    if args.include_pilot_weights:
        for run in ("F04", "F05"):
            root = project / "experiments/pilot_20261201/runs" / run
            if not (root / "best.pdparams").is_file():
                raise FileNotFoundError(root / "best.pdparams")
            paths.extend(p for p in root.iterdir() if p.is_file() and p.name != "last.pdparams")
    with ZipFile(target, "x", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(set(paths)):
            archive.write(path, path.relative_to(project).as_posix())
    target.with_suffix(".zip.sha256").write_text(file_hash(target) + "  " + target.name + "\n", encoding="utf-8")
    print(f"{target}: {target.stat().st_size:,} bytes; {len(set(paths))} files")


if __name__ == "__main__":
    main()

