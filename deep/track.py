"""Read plates in a video: YOLO + ByteTrack, majority vote per track (optional).

python -m deep.track --video street.mp4 --out annotated.mp4
"""

import argparse
from collections import Counter, defaultdict

import cv2

from classical.rectify import rectify_crop
from deep.ocr import build_reader
from utils.config import load_config, resolve


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", default="tracked.mp4")
    args = parser.parse_args()

    cfg = load_config(args.config)
    from ultralytics import YOLO

    model = YOLO(str(resolve(cfg["deep"]["yolo_weights"])))
    reader = build_reader(cfg)
    size = tuple(cfg["plate"]["size"])

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    votes: dict[int, Counter] = defaultdict(Counter)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        result = model.track(
            frame, persist=True, tracker="bytetrack.yaml", conf=cfg["deep"]["conf"], verbose=False
        )[0]
        if result.boxes is not None and result.boxes.id is not None:
            for box, track_id in zip(
                result.boxes.xyxy.cpu().numpy(), result.boxes.id.int().tolist(), strict=True
            ):
                x0, y0, x1, y1 = box.astype(int)
                crop = frame[max(y0, 0) : y1, max(x0, 0) : x1]
                if crop.size:
                    text, _ = reader.read(rectify_crop(crop, size))
                    if text:
                        votes[track_id][text] += 1
                label = votes[track_id].most_common(1)[0][0] if votes[track_id] else "..."
                cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 200, 0), 2)
                cv2.putText(
                    frame,
                    f"#{track_id} {label}",
                    (x0, max(y0 - 8, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 200, 0),
                    2,
                )
        writer.write(frame)

    cap.release()
    writer.release()
    for track_id, counter in sorted(votes.items()):
        text, n = counter.most_common(1)[0]
        print(f"track {track_id}: {text} ({n}/{sum(counter.values())} frames agree)")


if __name__ == "__main__":
    main()
