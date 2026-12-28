"""第 7 天：对路口视频的两个关键时段每约 0.2 秒检测一次人物。

运行：.venv/bin/python day7_dense_detect.py
这里只产生逐帧候选；相邻帧的编号不是身份 ID。
"""

import csv
from pathlib import Path

import cv2
import torch
from PIL import Image
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)


ROOT = Path(__file__).resolve().parent
VIDEO = ROOT / "work" / "People_waiting_to_cross_the_street.webm"
OUTPUT = ROOT / "work" / "day7_dense"
WINDOWS = [(7.0, 10.0), (12.0, 15.0)]
STEP = 0.2
MIN_SCORE = 0.4
FIELDS = ["segment", "target_s", "actual_s", "frame_index", "candidate_in_frame",
          "class_name", "score", "x1", "y1", "x2", "y2", "preview_file"]


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise FileNotFoundError(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or count <= 0:
        raise ValueError(f"Invalid video metadata: fps={fps}, frames={count}")

    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights).eval().cpu()
    rows = []
    sampled = 0
    seen_frames = set()
    try:
        for segment, (start, end) in enumerate(WINDOWS, 1):
            for step in range(round((end - start) / STEP) + 1):
                target = start + step * STEP
                frame_index = round(target * fps)
                if frame_index >= count or frame_index in seen_frames:
                    continue
                seen_frames.add(frame_index)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, bgr = cap.read()
                if not ok:
                    print(f"无法读取目标 {target:.2f}s（帧 {frame_index}）")
                    continue
                sampled += 1
                image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                with torch.inference_mode():
                    predictions = model([weights.transforms()(image)])[0]
                filename = f"street_{target:05.1f}s.jpg"
                rank = 0
                for box, label, score in zip(predictions["boxes"], predictions["labels"],
                                             predictions["scores"]):
                    if float(score) < MIN_SCORE:
                        break
                    rank += 1  # 延续原编号规则：所有类别先按分数排名。
                    if weights.meta["categories"][int(label)] != "person":
                        continue
                    x1, y1, x2, y2 = box.tolist()
                    rows.append({
                        "segment": segment, "target_s": f"{target:.2f}",
                        "actual_s": f"{frame_index / fps:.3f}", "frame_index": frame_index,
                        "candidate_in_frame": rank, "class_name": "person",
                        "score": f"{float(score):.3f}",
                        "x1": f"{x1:.1f}", "y1": f"{y1:.1f}",
                        "x2": f"{x2:.1f}", "y2": f"{y2:.1f}", "preview_file": filename,
                    })
                    cv2.rectangle(bgr, (round(x1), round(y1)), (round(x2), round(y2)),
                                  (0, 200, 255), 2)
                    caption = f"#{rank} person {float(score):.2f}"
                    pos = (max(0, round(x1)), max(25, round(y1) - 8))
                    cv2.putText(bgr, caption, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
                    cv2.putText(bgr, caption, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                if not cv2.imwrite(str(OUTPUT / filename), bgr):
                    raise OSError(f"无法写入 {filename}")
                print(f"{target:.1f}s → 实际 {frame_index / fps:.3f}s，人物候选 "
                      f"{sum(r['preview_file'] == filename for r in rows)}")
    finally:
        cap.release()

    csv_path = OUTPUT / "street_people_detections.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"共 {sampled} 帧、{len(rows)} 个人物候选：{csv_path}")


if __name__ == "__main__":
    main()
