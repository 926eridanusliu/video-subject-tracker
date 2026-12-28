"""第 3 天第 3 步：每隔约 0.2 秒检测一次，记录人物框与中心点。"""

import csv
from pathlib import Path

import cv2
import torch
from PIL import Image, ImageDraw
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)


ROOT = Path(__file__).resolve().parent
VIDEO = ROOT / "work" / "basketball_sample.mp4"
OUTPUT = ROOT / "work" / "day3_outputs"
SAMPLE_INTERVAL_SECONDS = 0.2
END_SECONDS = 4.0
MIN_SCORE = 0.5
FIELDS = ("target_s", "actual_s", "frame_index", "detected", "best_person_score", "score",
          "x1", "y1", "x2", "y2", "center_x", "center_y")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise FileNotFoundError(f"打不开视频：{VIDEO}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0:
        raise ValueError("无法读取视频帧率")

    weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    person_label = weights.meta["categories"].index("person")
    model = ssdlite320_mobilenet_v3_large(weights=weights).eval()
    preprocess = weights.transforms()
    rows = []
    last_frame_index = -1

    try:
        sample_count = round(END_SECONDS / SAMPLE_INTERVAL_SECONDS) + 1
        for sample_number in range(sample_count):
            target_s = sample_number * SAMPLE_INTERVAL_SECONDS
            frame_index = round(target_s * fps)
            if frame_index >= frame_count:
                break
            if frame_index <= last_frame_index:
                continue  # 采样间隔太密时，避免重复读取同一原始帧。
            last_frame_index = frame_index

            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError(f"读取第 {frame_index} 帧失败")
            actual_s = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            picture = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

            with torch.inference_mode():
                prediction = model([preprocess(picture)])[0]
            eligible = torch.where(
                (prediction["labels"] == person_label)
                & (prediction["scores"] >= MIN_SCORE)
            )[0]
            all_people = torch.where(prediction["labels"] == person_label)[0]

            row = {field: "" for field in FIELDS}
            row.update(target_s=f"{target_s:.1f}", actual_s=f"{actual_s:.3f}",
                       frame_index=frame_index, detected="no")
            if len(all_people) > 0:
                row["best_person_score"] = f"{float(prediction['scores'][all_people].max()):.3f}"
            if len(eligible) > 0:
                # 这个片段先只观察分数最高的一个人物；还没有做身份关联。
                i = int(eligible[prediction["scores"][eligible].argmax()])
                x1, y1, x2, y2 = prediction["boxes"][i].tolist()
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                row.update(detected="yes", score=f"{float(prediction['scores'][i]):.3f}",
                           x1=f"{x1:.3f}", y1=f"{y1:.3f}",
                           x2=f"{x2:.3f}", y2=f"{y2:.3f}",
                           center_x=f"{cx:.3f}", center_y=f"{cy:.3f}")
                if sample_number in (0, 6, 10, 20):
                    draw = ImageDraw.Draw(picture)
                    draw.rectangle((x1, y1, x2, y2), outline="red", width=4)
                    draw.ellipse((cx - 7, cy - 7, cx + 7, cy + 7),
                                 fill="yellow", outline="black", width=2)
            if sample_number in (0, 6, 10, 20):
                picture.save(OUTPUT / f"sample_{frame_index:03d}.jpg")
            rows.append(row)
            print(f"{actual_s:5.3f}s  帧 {frame_index:3d}  "
                  f"人物 {row['detected']:3s}  最高分 {row['best_person_score']:5s}  "
                  f"中心 ({row['center_x']}, {row['center_y']})")
    finally:
        cap.release()

    csv_path = OUTPUT / "sampled_person_boxes.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n共 {len(rows)} 帧；检出人物 {sum(r['detected'] == 'yes' for r in rows)} 帧")
    print(f"记录已保存：{csv_path}")


if __name__ == "__main__":
    main()
