"""CCPD (Chinese City Parking Dataset, ECCV 2018) annotations.

Every annotation lives in the file name, seven fields separated by '-':

    025-95_113-154&383_386&473-386&473_177&454_154&383_363&402-0_0_22_27_27_33_16-37-15.jpg
    area  tilt   box (tl, br)   4 corners from bottom-right      plate indices  bright blur

The plate indices point into PROVINCES (first character), ALPHABETS (second)
and ADS (the rest). This project reads the 6 characters after the province.
"""

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROVINCES = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", "苏", "浙", "京", "闽", "赣",
             "鲁", "豫", "鄂", "湘", "粤", "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁",
             "新", "警", "学", "O"]  # fmt: skip
ALPHABETS = list("ABCDEFGHJKLMNPQRSTUVWXYZO")
ADS = list("ABCDEFGHJKLMNPQRSTUVWXYZ0123456789O")
# characters that can appear in the 6 recognised positions ('O' marks "no character" in CCPD)
CHARSET = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789"


@dataclass
class PlateSample:
    path: Path
    subset: str
    box: np.ndarray  # x0, y0, x1, y1
    corners: np.ndarray  # 4 x 2, clockwise from bottom-right as in CCPD
    province: str
    text: str  # the 6 characters after the province
    brightness: int
    blurriness: int


def parse_name(path: Path, subset: str = "") -> PlateSample | None:
    """None for images without a plate annotation (e.g. ccpd_np)."""
    parts = Path(path).stem.split("-")
    if len(parts) != 7:
        return None
    _, _, box, corners, indices, bright, blur = parts
    (x0, y0), (x1, y1) = (map(int, p.split("&")) for p in box.split("_"))
    pts = np.array([list(map(int, p.split("&"))) for p in corners.split("_")], np.float32)
    idx = list(map(int, indices.split("_")))
    text = ALPHABETS[idx[1]] + "".join(ADS[i] for i in idx[2:])
    return PlateSample(
        path=Path(path),
        subset=subset or Path(path).parent.name,
        box=np.array([x0, y0, x1, y1], np.float32),
        corners=pts,
        province=PROVINCES[idx[0]],
        text=text.replace("O", ""),
        brightness=int(bright),
        blurriness=int(blur),
    )


def split_of(name: str, val: float = 0.1, test: float = 0.1, seed: int = 42) -> str:
    h = int(hashlib.md5(f"{seed}:{name}".encode()).hexdigest(), 16) % 10_000 / 10_000
    if h < test:
        return "test"
    if h < test + val:
        return "val"
    return "train"


def list_subset(root: Path, subset: str) -> list[PlateSample]:
    samples = (parse_name(p, subset) for p in sorted((root / subset).glob("*.jpg")))
    return [s for s in samples if s is not None]


def base_split(cfg: dict, split: str) -> list[PlateSample]:
    """A fixed-size, seeded sample of one split of the base subset (ccpd_base).

    It is split by a hash of the file name, so train / val / test never
    overlap however many images are drawn.
    """
    from utils.config import resolve

    root = resolve(cfg["paths"]["ccpd"])
    samples = [
        s
        for s in list_subset(root, cfg["data"]["base_subset"])
        if split_of(s.path.name, seed=cfg["seed"]) == split
    ]
    n = cfg["data"][f"{split}_images"]
    random.Random(cfg["seed"]).shuffle(samples)
    return samples[:n]


def subset_sample(cfg: dict, subset: str) -> list[PlateSample]:
    """Test images for one CCPD condition subset (base uses its test split)."""
    from utils.config import resolve

    if subset == cfg["data"]["base_subset"]:
        samples = base_split(cfg, "test")
    else:
        samples = list_subset(resolve(cfg["paths"]["ccpd"]), subset)
        random.Random(cfg["seed"]).shuffle(samples)
    return samples[: cfg["data"]["subset_images"]]
