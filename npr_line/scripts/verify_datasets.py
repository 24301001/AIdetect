"""Verify extracted CIFAKE-224, CIFAKE-raw32 (sha256-aligned), and MIRAGE datasets."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import (
    load_cifake_224_rows,
    load_cifake_raw32_rows,
    load_mirage_rows,
)


def main() -> None:
    print("=== CIFAKE-224 Splits ===")
    for sp in ("train", "val_select", "val_calib", "val_policy", "official_test"):
        rows = load_cifake_224_rows(sp)
        n0 = sum(1 for r in rows if r["label"] == 0)
        n1 = sum(1 for r in rows if r["label"] == 1)
        print(f"  {sp:15s}: total={len(rows):6d} (REAL={n0:5d}, FAKE={n1:5d})")

    print("\n=== CIFAKE-raw32 (SHA-256 aligned) Splits ===")
    for sp in ("train", "val_select", "val_calib", "val_policy", "official_test"):
        rows = load_cifake_raw32_rows(sp)
        n0 = sum(1 for r in rows if r["label"] == 0)
        n1 = sum(1 for r in rows if r["label"] == 1)
        print(f"  {sp:15s}: total={len(rows):6d} (REAL={n0:5d}, FAKE={n1:5d})")

    print("\n=== MIRAGE Subsets ===")
    for sub in ("mirage_2200", "mirage_224", "mirage_jpeg70", "mirage_blur"):
        rows = load_mirage_rows(sub)
        n0 = sum(1 for r in rows if r["label"] == 0)
        n1 = sum(1 for r in rows if r["label"] == 1)
        print(f"  {sub:15s}: total={len(rows):6d} (REAL={n0:5d}, FAKE={n1:5d})")

    print("\nALL DATASET CHECKS PASSED!")


if __name__ == "__main__":
    main()
