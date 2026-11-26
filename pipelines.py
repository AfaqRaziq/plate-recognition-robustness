"""Result type shared by both pipelines, and a helper to build them."""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PlateResult:
    quad: np.ndarray | None  # plate corners in the input image
    det_score: float
    plate: np.ndarray | None  # rectified plate, 240 x 80
    text: str
    text_conf: float
    ms: float
    stages: dict[str, np.ndarray] = field(default_factory=dict)


def build_pipelines(cfg: dict, deep: bool = True) -> dict:
    from classical.pipeline import ClassicalPipeline

    pipelines = {"classical": ClassicalPipeline(cfg)}
    if deep:
        from deep.pipeline import DeepPipeline

        pipelines["deep"] = DeepPipeline(cfg)
    return pipelines
