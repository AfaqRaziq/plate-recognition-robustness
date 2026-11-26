"""Convert CCPD file-name annotations into a YOLO detection dataset.

python -m data.prepare_yolo

Uses the seeded train / val / test samples of ccpd_base and writes
data/processed/yolo/{images,labels}/{train,val,test} plus data.yaml.
Images are hard-linked when possible, so the dataset costs almost no space.
"""

import argparse
import os
import shutil

import yaml
from PIL import Image

from data.ccpd import base_split
from utils.config import load_config, resolve


def link_or_copy(src, dst) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out = resolve(cfg["paths"]["processed"]) / "yolo"
    if out.exists():
        shutil.rmtree(out)

    for split in ("train", "val", "test"):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        samples = base_split(cfg, split)
        for s in samples:
            with Image.open(s.path) as im:  # reads the header only
                w, h = im.size
            x0, y0, x1, y1 = s.box
            cx, cy = (x0 + x1) / 2 / w, (y0 + y1) / 2 / h
            bw, bh = (x1 - x0) / w, (y1 - y0) / h
            link_or_copy(s.path, out / "images" / split / s.path.name)
            (out / "labels" / split / f"{s.path.stem}.txt").write_text(
                f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n"
            )
        print(f"{split}: {len(samples)} images")

    with open(out / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "path": str(out),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": {0: "plate"},
            },
            f,
            sort_keys=False,
        )


if __name__ == "__main__":
    main()
