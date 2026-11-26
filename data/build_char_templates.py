"""Mean character templates for the classical recogniser.

python -m data.build_char_templates

Segments the training crops with the same code the classical pipeline uses,
keeps plates that split into exactly the expected number of characters and
averages the glyphs per character. Run `python -m data.prepare_crops` first.
"""

import argparse
import csv

import numpy as np

from classical.recognise import normalise_char
from classical.segment import segment
from utils.config import load_config, resolve
from utils.image_io import read_image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    c = cfg["classical"]
    n_chars = cfg["plate"]["n_chars"]
    root = resolve(cfg["paths"]["processed"]) / "crops"
    with open(root / "train.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    glyphs: dict[str, list[np.ndarray]] = {}
    used = 0
    for row in rows:
        chars, _ = segment(read_image(root / "train" / row["file"]), c, n_chars)
        if len(chars) != n_chars or len(row["text"]) != n_chars:
            continue
        used += 1
        for char_img, label in zip(chars, row["text"], strict=True):
            glyphs.setdefault(label, []).append(normalise_char(char_img, c["template_size"]))

    labels = "".join(sorted(glyphs))
    templates = np.stack([np.mean(glyphs[ch], axis=0) for ch in labels]).astype(np.float32)
    out = resolve(cfg["paths"]["char_templates"])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, chars=np.array(labels), templates=templates)
    print(f"{used}/{len(rows)} plates segmented cleanly; templates for {labels} -> {out}")


if __name__ == "__main__":
    main()
