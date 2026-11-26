"""Failure examples with the intermediate images that explain them.

python -m analysis.failure_gallery --pipeline classical --degradation motion_blur --level 3

Picks images that the pipeline got wrong in results/robustness_per_image.csv,
re-runs them in debug mode and saves one panel per image to
results/figures/failures/.
"""

import argparse

import cv2
import numpy as np
import pandas as pd

import degrade
import restore
from data.ccpd import parse_name
from pipelines import build_pipelines
from utils.config import load_config, resolve
from utils.image_io import read_image, write_image

SCENE_H = 360  # full-image stages
PLATE_W = 360  # plate-sized stages


def caption_bar(text: str, width: int) -> np.ndarray:
    bar = np.full((28, width, 3), 255, np.uint8)
    cv2.putText(bar, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return bar


def tile(img: np.ndarray, title: str) -> np.ndarray:
    """Scene images get a fixed height, plates a fixed width."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    scale = PLATE_W / w if w > 2 * h else SCENE_H / h
    img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))))
    return np.vstack([caption_bar(title, img.shape[1]), img])


def row(tiles: list[np.ndarray]) -> np.ndarray:
    height = max(t.shape[0] for t in tiles)
    padded = [
        cv2.copyMakeBorder(t, 0, height - t.shape[0], 0, 8, cv2.BORDER_CONSTANT, value=(255,) * 3)
        for t in tiles
    ]
    return np.hstack(padded)


def panel(rows: list[np.ndarray], caption: str) -> np.ndarray:
    width = max(r.shape[1] for r in rows)
    rows = [
        cv2.copyMakeBorder(r, 0, 8, 0, width - r.shape[1], cv2.BORDER_CONSTANT, value=(255,) * 3)
        for r in rows
    ]
    return np.vstack([caption_bar(caption, width), *rows])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--pipeline", default="classical", choices=["classical", "deep"])
    parser.add_argument("--degradation", default="motion_blur")
    parser.add_argument("--level", type=int, default=3)
    parser.add_argument("--restoration", action="store_true")
    parser.add_argument("-n", type=int, default=6)
    args = parser.parse_args()

    cfg = load_config(args.config)
    results = resolve(cfg["paths"]["results"])
    df = pd.read_csv(results / "robustness_per_image.csv")
    failed = df[
        (df["pipeline"] == args.pipeline)
        & (df["degradation"] == args.degradation)
        & (df["level"] == args.level)
        & (df["restoration"] == args.restoration)
        & (~df["plate_correct"])
    ].head(args.n)
    if failed.empty:
        raise SystemExit("no failures for that setting")

    pipeline = build_pipelines(cfg, deep=args.pipeline == "deep")[args.pipeline]
    base = cfg["data"]["base_subset"]
    root = resolve(cfg["paths"]["ccpd"]) / base
    out = results / "figures" / "failures"
    out.mkdir(parents=True, exist_ok=True)

    for i, (_, record) in enumerate(failed.iterrows()):
        sample = parse_name(root / record["image"], base)
        img = read_image(sample.path)
        if args.degradation != "none":
            value, seed = record["value"], int(record["seed"])
            img, _ = degrade.apply(img, args.degradation, value, seed=seed)
            if args.restoration:
                img, _ = restore.apply(img, args.degradation, value, cfg["restore"])
        result = pipeline.run(img, debug=True)
        tiles = [tile(img, f"input, {args.degradation} level {args.level}")]
        tiles += [tile(v, k) for k, v in result.stages.items()]
        scenes = [t for t in tiles if t.shape[1] != PLATE_W]
        plates = [t for t in tiles if t.shape[1] == PLATE_W]
        caption = f"truth {record['gt']}   read '{result.text}'   IoU {record['iou']:.2f}"
        image = panel([row(scenes), *([row(plates)] if plates else [])], caption)
        restored = "_restored" if args.restoration else ""
        name = f"{args.pipeline}_{args.degradation}_L{args.level}{restored}_{i:02d}.jpg"
        write_image(out / name, image)
        print(f"wrote {out / name}")


if __name__ == "__main__":
    main()
