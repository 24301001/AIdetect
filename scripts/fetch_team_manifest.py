"""Fetch only manifest/duplicate metadata from the 3.7 GB multipart dataset ZIP.

Uses strict HTTP ranges; never falls back to downloading the complete image pack.
"""
import argparse
import io
import json
from pathlib import Path
import sys
import urllib.request
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiment_io import file_hash, write_json
from http_ranges import read_range


class RemoteMultipart(io.RawIOBase):
    def __init__(self, assets):
        self.assets, self.position, self.downloaded = assets, 0, 0
        self.total = sum(a["size"] for a in assets)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + (0 if whence == 0 else self.position if whence == 1 else self.total)
        if self.position < 0:
            raise ValueError("negative seek")
        return self.position

    def read(self, size=-1):
        size = self.total - self.position if size < 0 else min(size, self.total - self.position)
        if size > 32 * 1024 * 1024:
            raise ValueError("refusing a range above 32 MiB; no bulk image download")
        result = bytearray()
        start = 0
        for asset in self.assets:
            end = start + asset["size"]
            if size and start <= self.position < end:
                local = self.position - start
                count = min(size, end - self.position)
                downloaded = 0
                while downloaded < count:
                    length = min(1024 * 1024, count - downloaded)
                    block = read_range(asset["browser_download_url"], local + downloaded, length, asset["size"])
                    self.downloaded += len(block)
                    result.extend(block)
                    downloaded += len(block)
                self.position += count
                size -= count
            start = end
        return bytes(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/local/team")
    parser.add_argument("--release", default="dataset-2026-11-28")
    parser.add_argument("--release-json", help="optional cached GitHub release JSON, object or list")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if args.release_json:
        release = json.loads(Path(args.release_json).read_text(encoding="utf-8"))
        if isinstance(release, list):
            release = next(r for r in release if r["tag_name"] == args.release)
    else:
        request = urllib.request.Request(
            f"https://api.github.com/repos/24301001/AIdetect/releases/tags/{args.release}",
            headers={"User-Agent": "TinyJudge-E-manifest-reader"})
        with urllib.request.urlopen(request, timeout=30) as response:
            release = json.load(response)
    names = [f"TinyJudge_CIFAKE_224.zip.part{i}of2" for i in (1, 2)]
    assets = [next(a for a in release["assets"] if a["name"] == n) for n in names]
    remote = RemoteMultipart(assets)
    with ZipFile(remote) as archive:
        selected = [n for n in archive.namelist() if Path(n).name in ("manifest.csv", "duplicates.csv")]
        if len([n for n in selected if Path(n).name == "manifest.csv"]) != 1:
            raise RuntimeError("expected exactly one data-team manifest")
        for name in selected:
            target = output / Path(name).name
            if target.exists():
                raise FileExistsError(target)
            target.write_bytes(archive.read(name))
            print(f"Saved {target}, SHA256={file_hash(target)}", flush=True)
    write_json(output / "provenance.json", {
        "release_url": release["html_url"], "assets": [{k: a.get(k) for k in
            ("name", "size", "digest", "browser_download_url")} for a in assets],
        "downloaded_bytes": remote.downloaded,
        "manifest_sha256": file_hash(output / "manifest.csv"),
        "verification": "HTTP range extraction; full 3.7 GB archive checksum not verified",
    })
    print(f"Downloaded metadata only: {remote.downloaded:,} bytes", flush=True)


if __name__ == "__main__":
    main()

