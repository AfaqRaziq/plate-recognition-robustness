"""Get CCPD2019 into data/raw/CCPD2019.

Full dataset (13 GB, download CCPD2019.tar.xz from https://github.com/detectRecog/CCPD):
    python -m data.download --archive path/to/CCPD2019.tar.xz

Small test sample, streamed from the official Google Drive copy:
    python -m data.download --sample 2000 --max-gb 1

The archive is one compressed stream stored folder by folder, so the sample
keeps up to N images of each folder it passes and stops once the byte budget
is spent. Only the folders near the start of the archive are reached with a
small budget; the script prints what it got.
"""

import argparse
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath

from data.ccpd import list_subset
from utils.config import load_config, resolve

DRIVE_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1rdEsCUcIUaYOVRkx5IMTRNA7PcGMmSgc&export=download&confirm=t"
)


class _CountingStream:
    def __init__(self, raw):
        self.raw, self.bytes = raw, 0

    def read(self, size=-1):
        chunk = self.raw.read(size)
        self.bytes += len(chunk)
        return chunk


def stream_sample(dest: Path, per_folder: int, max_bytes: float) -> dict[str, int]:
    counts: dict[str, int] = {}
    stream = _CountingStream(urllib.request.urlopen(DRIVE_URL, timeout=60))
    with tarfile.open(fileobj=stream, mode="r|xz") as archive:
        for member in archive:
            if stream.bytes > max_bytes:
                break
            path = PurePosixPath(member.name)
            # CCPD2019/<folder>/<name>.jpg; nothing else is kept
            if not member.isfile() or len(path.parts) != 3 or path.suffix != ".jpg":
                continue
            folder = path.parts[1]
            if counts.get(folder, 0) >= per_folder:
                continue
            target = dest / folder / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.extractfile(member).read())
            counts[folder] = counts.get(folder, 0) + 1
    print(f"read {stream.bytes / 1e9:.2f} GB of the archive")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--archive", help="CCPD2019.tar.xz (skip if already extracted)")
    parser.add_argument("--sample", type=int, help="stream at most N images per folder")
    parser.add_argument("--max-gb", type=float, default=1.0, help="download budget for --sample")
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = resolve(cfg["paths"]["ccpd"])
    if args.sample:
        stream_sample(root, args.sample, args.max_gb * 1e9)
    elif args.archive:
        root.parent.mkdir(parents=True, exist_ok=True)
        print(f"extracting {args.archive} (this takes a while)")
        with tarfile.open(Path(args.archive)) as t:
            # the "data" filter blocks path traversal; it exists from 3.11.4
            if hasattr(tarfile, "data_filter"):
                t.extractall(root.parent, filter="data")
            else:
                t.extractall(root.parent)

    if not root.exists():
        raise SystemExit(f"{root} not found; pass --archive or --sample")
    for folder in sorted(p.name for p in root.iterdir() if p.is_dir()):
        print(f"{folder:16s} {len(list_subset(root, folder)):7d} annotated images")


if __name__ == "__main__":
    main()
