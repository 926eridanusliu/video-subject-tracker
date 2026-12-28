"""在主体清晰的猫视频中，每约 0.2 秒检测一次并连接候选框。

这个示例只假设画面里有一个明显主体；类别可能误判，因此类别不作为硬门槛。
输出逐点轨迹、诊断图；未检出的点不伪造框。
"""

import csv
import math
from pathlib import Path

import cv2
import torch
from PIL import Image
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)


ROOT = Path(__file__).resolve().parent
VIDEO = ROOT / "work" / "Cat_Plays.webm"
OUTPUT = ROOT / "work" / "day7_cat"
FIELDS = ["time_s", "frame_index", "x1", "y1", "x2", "y2", "class_name",
          "score", "candidate_number", "selection", "preview_file"]


def overlap(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection) if area_a + area_b > intersection else 0


def candidates(result, names, width, height):
    items = []
    for number, (box_tensor, label, score_tensor) in enumerate(
            zip(result["boxes"], result["labels"], result["scores"]), 1):
        score = float(score_tensor)
        if score < 0.35:
            break
        box = box_tensor.tolist()
        area_fraction = (box[2] - box[0]) * (box[3] - box[1]) / (width * height)
        if not 0.02 <= area_fraction <= 0.60:
            continue
        items.append((number, box, names[int(label)], score, area_fraction))
    return items


def choose(items, previous, width, height):
    if not items:
        return None
    if previous is None:
        return max(items, key=lambda item: item[3] * math.sqrt(item[4]))

    def quality(item):
        _, box, _, score, area_fraction = item
        iou = overlap(box, previous)
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        px, py = (previous[0] + previous[2]) / 2, (previous[1] + previous[3]) / 2
        distance = math.hypot((cx - px) / width, (cy - py) / height)
        previous_area = (previous[2] - previous[0]) * (previous[3] - previous[1]) / (width * height)
        area_consistency = min(area_fraction, previous_area) / max(area_fraction, previous_area)
        return 0.65 * iou - 0.40 * distance + 0.15 * score + 0.10 * area_consistency

    chosen = max(items, key=quality)
    box = chosen[1]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    px, py = (previous[0] + previous[2]) / 2, (previous[1] + previous[3]) / 2
    distance = math.hypot((cx - px) / width, (cy - py) / height)
    if overlap(box, previous) < 0.05 and distance > 0.18:
        return None
    return chosen


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise FileNotFoundError(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or frame_count <= 0:
        raise ValueError("无效的帧率或帧数")
    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights).eval().cpu()
    rows = []
    missed = []
    previous = None
    sample_every = max(1, round(fps * 0.2))
    try:
        for frame_index in range(0, frame_count, sample_every):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError(f"读取第 {frame_index} 帧失败")
            image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            with torch.inference_mode():
                result = model([weights.transforms()(image)])[0]
            items = candidates(result, weights.meta["categories"], width, height)
            selected = choose(items, previous, width, height)
            if selected is None:
                missed.append(frame_index)
                continue
            number, box, name, score, _ = selected
            previous = box
            preview_name = f"cat_{frame_index:03d}.jpg" if frame_index % round(fps) < sample_every else ""
            rows.append({"time_s": f"{frame_index / fps:.3f}", "frame_index": frame_index,
                         **{key: f"{value:.1f}" for key, value in zip(("x1", "y1", "x2", "y2"), box)},
                         "class_name": name, "score": f"{score:.3f}",
                         "candidate_number": number, "selection": "continuity_heuristic",
                         "preview_file": preview_name})
            if preview_name:
                a, b, c, d = map(round, box)
                cv2.rectangle(bgr, (a, b), (c, d), (0, 210, 255), 3)
                cv2.putText(bgr, f"track #{number}: {name} {score:.2f}",
                            (max(0, a), max(25, b - 10)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (20, 20, 20), 3)
                cv2.imwrite(str(OUTPUT / preview_name), bgr)
    finally:
        cap.release()

    path = OUTPUT / "cat_trajectory.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"视频 {frame_count} 帧/{frame_count / fps:.2f}s；采样 {len(rows) + len(missed)} 帧，选中 {len(rows)}，漏点 {len(missed)}")
    print("类别统计:", {name: sum(row["class_name"] == name for row in rows)
                        for name in sorted(set(row["class_name"] for row in rows))})
    print("漏点帧号:", missed)
    print("轨迹:", path)


if __name__ == "__main__":
    main()
