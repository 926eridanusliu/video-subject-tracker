"""第 3 天第 4 步：用相邻框 IoU 建立临时轨迹，并标记低分帧待检查。"""

import csv
from pathlib import Path

import cv2
import torch
from PIL import Image
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)


ROOT = Path(__file__).resolve().parent
VIDEO = ROOT / "work" / "basketball_sample.mp4"
OUTPUT = ROOT / "work" / "day3_outputs"
INTERVAL_SECONDS = 0.2
END_SECONDS = 4.0
START_SCORE = 0.5
TENTATIVE_SCORE = 0.25
MIN_IOU = 0.3
TRACK_FIELDS = ("time_s", "frame_index", "track_id", "status", "review_reason", "score", "iou",
                "x1", "y1", "x2", "y2", "center_x", "center_y")
REVIEW_FIELDS = ("time_s", "frame_index", "reason", "score", "iou", "image_file", "decision")


def area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def iou(box_a, box_b):
    overlap = [max(box_a[0], box_b[0]), max(box_a[1], box_b[1]),
               min(box_a[2], box_b[2]), min(box_a[3], box_b[3])]
    intersection = area(overlap)
    union = area(box_a) + area(box_b) - intersection
    return intersection / union if union else 0.0


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise FileNotFoundError(f"打不开视频：{VIDEO}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0:
        raise ValueError("无法读取帧率")

    weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    person_label = weights.meta["categories"].index("person")
    model = ssdlite320_mobilenet_v3_large(weights=weights).eval()
    preprocess = weights.transforms()

    preview_path = OUTPUT / "provisional_track.mp4"
    writer = cv2.VideoWriter(str(preview_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             1 / INTERVAL_SECONDS, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("无法创建预览视频")

    previous_box = None
    started = False
    lost = False
    rows, reviews = [], []
    try:
        count = round(END_SECONDS / INTERVAL_SECONDS) + 1
        for n in range(count):
            frame_index = round(n * INTERVAL_SECONDS * fps)
            if frame_index >= frame_count:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError(f"读取第 {frame_index} 帧失败")
            actual_s = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            with torch.inference_mode():
                detection = model([preprocess(image)])[0]

            # 检测输出中只挑 person。较低分数保留为候选，不能直接算确认。
            candidates = torch.where(
                (detection["labels"] == person_label)
                & (detection["scores"] >= TENTATIVE_SCORE)
            )[0].tolist()
            row = {field: "" for field in TRACK_FIELDS}
            row.update(time_s=f"{actual_s:.3f}", frame_index=frame_index)
            chosen = None
            match_iou = None

            if lost:
                row["status"] = "lost"  # 本演示丢失后不自动认回同一个 ID。
            elif not started:
                strong = [i for i in candidates if float(detection["scores"][i]) >= START_SCORE]
                if strong:
                    chosen = max(strong, key=lambda i: float(detection["scores"][i]))
                    row["status"] = "confirmed"
                    started = True
                else:
                    row["status"] = "not_started"
            elif candidates:
                # 下一帧可能有多个 person 候选；找与上一框最重叠的一个。
                chosen = max(candidates, key=lambda i: iou(previous_box, detection["boxes"][i].tolist()))
                score_choice = max(candidates, key=lambda i: float(detection["scores"][i]))
                match_iou = iou(previous_box, detection["boxes"][chosen].tolist())
                if match_iou < MIN_IOU:
                    chosen = None
                    lost = True
                    row["status"] = "lost"
                else:
                    score = float(detection["scores"][chosen])
                    reasons = []
                    if score < START_SCORE:
                        reasons.append("low_score")
                    if chosen != score_choice:
                        reasons.append("selection_disagreement")
                    row["review_reason"] = ";".join(reasons)
                    row["status"] = "review" if reasons else "confirmed"
            else:
                lost = True
                row["status"] = "lost"

            if chosen is not None:
                box = detection["boxes"][chosen].tolist()
                score = float(detection["scores"][chosen])
                cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                row.update(track_id=1, score=f"{score:.3f}",
                           iou="" if match_iou is None else f"{match_iou:.3f}",
                           x1=f"{box[0]:.2f}", y1=f"{box[1]:.2f}",
                           x2=f"{box[2]:.2f}", y2=f"{box[3]:.2f}",
                           center_x=f"{cx:.2f}", center_y=f"{cy:.2f}")
                previous_box = box  # review 框仅用于继续提出临时建议；仍需人工检查。

                color = (0, 180, 0) if row["status"] == "confirmed" else (0, 165, 255)
                x1, y1, x2, y2 = map(round, box)
                cv2.rectangle(bgr, (x1, y1), (x2, y2), color, 4)
                cv2.circle(bgr, (round(cx), round(cy)), 7, (0, 255, 255), -1)
                cv2.putText(bgr, f"ID 1 {row['status']} {score:.2f}",
                            (max(0, x1), max(28, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
                if row["status"] == "review":
                    name = f"review_{frame_index:03d}.jpg"
                    cv2.imwrite(str(OUTPUT / name), bgr)
                    reviews.append(dict(time_s=row["time_s"], frame_index=frame_index,
                                        reason=row["review_reason"],
                                        score=row["score"], iou=row["iou"],
                                        image_file=name, decision=""))
            elif row["status"] == "lost":
                cv2.putText(bgr, "TRACK LOST", (40, 75),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

            cv2.putText(bgr, f"{actual_s:.3f}s  frame {frame_index}", (30, height - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
            if n in (0, 10, 19, 20):
                cv2.imwrite(str(OUTPUT / f"track_{frame_index:03d}.jpg"), bgr)
            writer.write(bgr)
            rows.append(row)
            print(f"{actual_s:5.3f}s 帧 {frame_index:3d} {row['status']:11s} "
                  f"score={str(row['score']):5s} IoU={str(row['iou']):5s}")
    finally:
        cap.release()
        writer.release()

    with (OUTPUT / "provisional_trajectory.csv").open("w", newline="", encoding="utf-8") as f:
        csv_writer = csv.DictWriter(f, fieldnames=TRACK_FIELDS)
        csv_writer.writeheader()
        csv_writer.writerows(rows)
    with (OUTPUT / "review_queue.csv").open("w", newline="", encoding="utf-8") as f:
        csv_writer = csv.DictWriter(f, fieldnames=REVIEW_FIELDS)
        csv_writer.writeheader()
        csv_writer.writerows(reviews)
    print(f"\n临时轨迹 {len(rows)} 帧；待检查 {len(reviews)} 帧。")
    print(f"预览视频：{preview_path}")
    print(f"检查清单：{OUTPUT / 'review_queue.csv'}")


if __name__ == "__main__":
    main()
