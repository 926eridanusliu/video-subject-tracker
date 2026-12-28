"""第 3 天第 1 步：比较相隔约 0.2 秒的两个人物检测框中心。"""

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
TIMES_SECONDS = (0.0, 0.2)
THRESHOLD = 0.5


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise FileNotFoundError(f"打不开视频：{VIDEO}")

    weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    model = ssdlite320_mobilenet_v3_large(weights=weights).eval()
    preprocess = weights.transforms()
    fps = cap.get(cv2.CAP_PROP_FPS)

    try:
        for seconds in TIMES_SECONDS:
            frame_index = round(seconds * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError(f"第 {frame_index} 帧读取失败")
            actual_seconds = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            picture = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

            with torch.inference_mode():
                prediction = model([preprocess(picture)])[0]

            # 只看人物；如果有多人，先取分数最高的一个作演示。
            person_indices = torch.where(
                (prediction["labels"] == 1) & (prediction["scores"] >= THRESHOLD)
            )[0]
            if len(person_indices) == 0:
                print(f"第 {frame_index} 帧：未检出足够可信的人物")
                continue
            i = person_indices[prediction["scores"][person_indices].argmax()]
            x1, y1, x2, y2 = prediction["boxes"][i].tolist()

            # 横坐标是左右边界的平均；纵坐标是上下边界的平均。
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            print(
                f"目标 {seconds:.1f}s → 帧 {frame_index}，实际 {actual_seconds:.3f}s；"
                f"person 分数 {float(prediction['scores'][i]):.3f}；"
                f"框 [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]；"
                f"中心 ({center_x:.1f}, {center_y:.1f})"
            )

            draw = ImageDraw.Draw(picture)
            draw.rectangle((x1, y1, x2, y2), outline="red", width=4)
            radius = 7
            draw.ellipse(
                (center_x - radius, center_y - radius, center_x + radius, center_y + radius),
                fill="yellow",
                outline="black",
                width=2,
            )
            picture.save(OUTPUT / f"center_frame_{frame_index:03d}.jpg")
    finally:
        cap.release()


if __name__ == "__main__":
    main()
