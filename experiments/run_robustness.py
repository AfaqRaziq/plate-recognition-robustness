"""The degradation study: pipeline x degradation x level x restoration.

python -m experiments.run_robustness [--classical-only]

Each clean test image is degraded once per (degradation, level), optionally
restored, and the *same* image is passed to both pipelines. Writes
results/robustness.csv (one row per setting) and
results/robustness_per_image.csv (one row per image and setting).
"""

import argparse

import numpy as np
from tqdm import tqdm

import degrade
import restore
from data.ccpd import base_split
from experiments.metrics import score_result, summarise, write_csv
from pipelines import build_pipelines
from utils.config import load_config, resolve, set_seed
from utils.geometry import compose, quad_to_box, transform_points
from utils.image_io import read_image


def settings(cfg: dict):
    """Clean baseline, then every degradation level with restoration off and on."""
    yield "none", 0, 0.0, False
    for kind in degrade.DEGRADATIONS:
        for level, value in enumerate(cfg["degrade"][kind]):
            for restoration in (False, True):
                yield kind, level, float(value), restoration


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--classical-only", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    pipelines = build_pipelines(cfg, deep=not args.classical_only)
    samples = base_split(cfg, "test")[: cfg["experiment"]["n_images"]]
    iou_t = cfg["experiment"]["iou_threshold"]
    all_settings = list(settings(cfg))

    per_image = []
    for i, s in enumerate(tqdm(samples, desc="images")):
        clean = read_image(s.path)
        for kind, level, value, restoration in all_settings:
            if kind == "none":
                img, matrix = clean, None
            else:
                img, matrix = degrade.apply(clean, kind, value, seed=cfg["seed"] + i)
                if restoration:
                    img, fix = restore.apply(img, kind, value, cfg["restore"])
                    matrix = compose(matrix, fix)
            gt_box = quad_to_box(transform_points(s.corners, matrix))
            for name, pipeline in pipelines.items():
                row = score_result(pipeline.run(img), gt_box, s.text, iou_t)
                per_image.append(
                    {
                        "image": s.path.name,
                        "gt": s.text,
                        "seed": cfg["seed"] + i,
                        "pipeline": name,
                        "degradation": kind,
                        "level": level,
                        "value": value,
                        "restoration": restoration,
                        **row,
                    }
                )

    summary = []
    keys = sorted(
        {
            (r["pipeline"], r["degradation"], r["level"], r["value"], r["restoration"])
            for r in per_image
        }
    )
    for pipeline, kind, level, value, restoration in keys:
        rows = [
            r
            for r in per_image
            if (r["pipeline"], r["degradation"], r["level"], r["restoration"])
            == (pipeline, kind, level, restoration)
        ]
        summary.append(
            {
                "pipeline": pipeline,
                "degradation": kind,
                "level": level,
                "value": value,
                "restoration": restoration,
                **summarise(rows),
            }
        )

    results = resolve(cfg["paths"]["results"])
    write_csv(results / "robustness_per_image.csv", per_image)
    write_csv(results / "robustness.csv", summary)
    clean = [r for r in summary if r["degradation"] == "none"]
    for r in clean:
        print(
            f"{r['pipeline']:10s} clean: recall {r['recall']:.3f}  plate acc {r['plate_accuracy']:.3f}"
        )
    print(f"{np.sum([r['images'] for r in summary])} pipeline runs in total")


if __name__ == "__main__":
    main()
