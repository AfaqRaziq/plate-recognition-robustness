"""Both pipelines on CCPD's real hard cases (condition subsets).

python -m experiments.eval_subsets [--classical-only]

Writes results/subsets.csv: detection precision / recall / mAP@0.5, character
and full-plate accuracy and FPS per pipeline and subset.
"""

import argparse

from tqdm import tqdm

from data.ccpd import subset_sample
from experiments.metrics import score_result, summarise, write_csv
from pipelines import build_pipelines
from utils.config import load_config, resolve, set_seed
from utils.image_io import read_image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--classical-only", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    pipelines = build_pipelines(cfg, deep=not args.classical_only)
    iou_t = cfg["experiment"]["iou_threshold"]

    summary = []
    for subset in cfg["data"]["subsets"]:
        samples = subset_sample(cfg, subset)
        if not samples:
            print(f"skip {subset}: no images found")
            continue
        rows = {name: [] for name in pipelines}
        for s in tqdm(samples, desc=subset):
            img = read_image(s.path)
            for name, pipeline in pipelines.items():
                rows[name].append(score_result(pipeline.run(img), s.box, s.text, iou_t))
        for name, r in rows.items():
            summary.append({"pipeline": name, "subset": subset, **summarise(r)})

    write_csv(resolve(cfg["paths"]["results"]) / "subsets.csv", summary)


if __name__ == "__main__":
    main()
