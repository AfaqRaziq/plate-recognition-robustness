import numpy as np


class PlateDetector:
    """YOLO fine-tuned on CCPD plate boxes (single class)."""

    def __init__(self, weights: str, conf: float = 0.25, imgsz: int = 640, device=None):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.conf = conf
        self.imgsz = imgsz
        self.device = device

    def predict(self, img: np.ndarray) -> tuple[np.ndarray, float] | None:
        """Most confident box as (x0, y0, x1, y1), confidence."""
        result = self.model.predict(
            img, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False
        )[0]
        if result.boxes is None or len(result.boxes) == 0:
            return None
        best = int(result.boxes.conf.argmax())
        box = result.boxes.xyxy[best].cpu().numpy().astype(np.float32)
        return box, float(result.boxes.conf[best])
