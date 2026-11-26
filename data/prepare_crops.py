"""Rectified 240 x 80 plate crops from the ground-truth corners.

python -m data.prepare_crops

Feeds the CRNN (deep/train_crnn.py) and the character templates
(data/build_char_templates.py). Writes data/processed/crops/{split}/ and a
{split}.csv with file name and plate text.
"""

import argparse
import csv
import shutil

from data.ccpd import base_split
from utils.config import load_config, resolve
from utils.geometry import warp_quad
from utils.image_io import read_image, write_image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    size = tuple(cfg["plate"]["size"])
    out = resolve(cfg["paths"]["processed"]) / "crops"
    if out.exists():
        shutil.rmtree(out)

    for split in ("train", "val"):
        (out / split).mkdir(parents=True)
        rows = []
        for i, s in enumerate(base_split(cfg, split)):
            name = f"{i:06d}.jpg"
            write_image(out / split / name, warp_quad(read_image(s.path), s.corners, size))
            rows.append({"file": name, "text": s.text})
        with open(out / f"{split}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["file", "text"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"{split}: {len(rows)} crops")


if __name__ == "__main__":
    main()
