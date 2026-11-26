"""Fine-tune YOLO on CCPD plate boxes.

python -m deep.train_yolo

Run `python -m data.prepare_yolo` first. Writes weights/plate_yolo.pt and
results/yolo_test.csv (mAP on the held-out ccpd_base test split).
"""

import argparse
import csv
import shutil

from utils.config import load_config, resolve, set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=2, help="data loader processes")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    d = cfg["deep"]

    from ultralytics import YOLO

    data_yaml = resolve(cfg["paths"]["processed"]) / "yolo" / "data.yaml"
    project = resolve(cfg["paths"]["weights"]) / "runs"
    YOLO(d["base_model"]).train(
        data=str(data_yaml),
        epochs=d["epochs"],
        imgsz=d["imgsz"],
        batch=d["batch"],
        seed=cfg["seed"],
        deterministic=True,
        project=str(project),
        name="plate",
        exist_ok=True,
        device=args.device,
        workers=args.workers,
        fliplr=0.0,  # mirrored plates do not exist
        # turning mosaic off near the end rebuilds the data loader, which hung on Windows
        close_mosaic=0,
    )
    target = resolve(d["yolo_weights"])
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(project / "plate" / "weights" / "best.pt", target)

    metrics = YOLO(str(target)).val(data=str(data_yaml), split="test", imgsz=d["imgsz"])
    out = resolve(cfg["paths"]["results"]) / "yolo_test.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "precision", "recall", "map50", "map50_95"])
        writer.writerow(
            [
                d["base_model"],
                round(float(metrics.box.mp), 4),
                round(float(metrics.box.mr), 4),
                round(float(metrics.box.map50), 4),
                round(float(metrics.box.map), 4),
            ]
        )
    print(f"saved {target}; test mAP@0.5 {metrics.box.map50:.4f}")


if __name__ == "__main__":
    main()
