"""Generate label-blind detector packets from the four new whole-video holdouts.

Run with the existing project's Python environment:
  <EARLY_PROJECT_ROOT>/.venv/bin/python day9_blind_packets.py

The teacher folder has only past/current frames, numbered candidate boxes, and
a manifest. Detector class names, scores and any human decisions stay private.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)

ROOT = Path(__file__).resolve().parent
SOURCE = Path("<EARLY_PROJECT_ROOT>/work")
OUT = ROOT / "work/day9_blind"
PRIVATE = ROOT / "work/day9_private"
CHECKPOINTS = {
    "4439948-hd_1080_1920_30fps.mp4": (1, 4),
    "5703372-uhd_2160_3744_30fps.mp4": (4, 22),
    "6945213-hd_1080_1920_30fps.mp4": (2, 8),
    "7703997-hd_1080_1920_25fps.mp4": (2, 8),
}


def frame_at(cap: cv2.VideoCapture, second: int, fps: float) -> Image.Image:
    cap.set(cv2.CAP_PROP_POS_FRAMES, round(second * fps))
    ok, frame = cap.read()
    if not ok:
        raise ValueError(f"Cannot read frame at {second}s")
    h, w = frame.shape[:2]
    scale = min(1.0, 960 / max(h, w))
    if scale < 1:
        frame = cv2.resize(frame, (round(w * scale), round(h * scale)))
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union else 0


def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights).eval().cpu()
    model.requires_grad_(False)
    OUT.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 24)
    manifest, private_rows = [], []
    for filename, checkpoints in CHECKPOINTS.items():
        path = SOURCE / filename
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise FileNotFoundError(path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        try:
            for t in checkpoints:
                if t >= duration:
                    raise ValueError(f"Checkpoint {t}s beyond {filename}: {duration:.2f}s")
                case_id = f"{path.stem.split('-')[0]}_{t}s"
                frames = []
                for moment in sorted({max(0, t - 2), max(0, t - 1), t}):
                    im = frame_at(cap, moment, fps)
                    ids = []
                    if moment == t:
                        with torch.inference_mode():
                            pred = model([weights.transforms()(im)])[0]
                        boxes = []
                        for box, score, label in zip(pred["boxes"], pred["scores"], pred["labels"]):
                            if float(score) < .25 or len(boxes) >= 8:
                                break
                            box = [float(v) for v in box.tolist()]
                            if any(iou(box, prev) >= .8 for prev in boxes):
                                continue
                            boxes.append(box)
                            candidate_id = len(boxes)
                            ids.append(candidate_id)
                            private_rows.append({"case_id": case_id, "candidate_id": candidate_id,
                                "class_name": weights.meta["categories"][int(label)],
                                "detector_score": round(float(score), 4),
                                "box_xyxy": " ".join(f"{v:.1f}" for v in box)})
                        draw = ImageDraw.Draw(im)
                        for number, box in enumerate(boxes, 1):
                            draw.rectangle(box, outline=(255, 150, 0), width=4)
                            x, y = max(0, round(box[0])), max(0, round(box[1]) - 34)
                            draw.rectangle((x, y, x + 56, y + 32), fill=(10, 10, 10))
                            draw.text((x + 3, y + 1), f"#{number}", font=font, fill="white")
                    out_name = f"{case_id}_t{moment:02d}.jpg"
                    im.save(OUT / out_name, quality=88)
                    frames.append({"second": moment, "file": out_name,
                                   "candidate_ids": ids if moment == t else []})
                manifest.append({"case_id": case_id, "video_id": path.stem.split('-')[0],
                    "observed_until_s": t, "duration_seconds": round(duration, 3),
                    "frames": frames,
                    "recommendation_options": ["recommend", "none", "invalid_candidate", "uncertain", "out_of_scope"]})
                print(f"{case_id}: candidates {ids}", flush=True)
        finally:
            cap.release()
    (OUT / "blind_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with (PRIVATE / "detections.csv").open("w", newline="") as fh:
        fields = ["case_id", "candidate_id", "class_name", "detector_score", "box_xyxy"]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(private_rows)
    print(f"Wrote {len(manifest)} blind cases to {OUT}")


if __name__ == "__main__":
    main()
