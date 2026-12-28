"""第 2 天：从视频按时间取帧，再用昨天的模型逐帧检测。"""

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
OUTPUT_DIR = ROOT / "work" / "day2_outputs"
TIMES_SECONDS = (0, 4, 8)
THRESHOLD = 0.5


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise FileNotFoundError(f"无法打开视频：{VIDEO}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0:
        raise ValueError("读取不到有效的帧率")
    print(f"fps={fps:.3f}, 总帧数={frame_count}, 时长≈{frame_count / fps:.2f}s")
    print(f"画面尺寸：{width}×{height}")

    # 与昨天检测 dog.jpg 使用同一类 TorchVision 预训练模型。
    weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    model = ssdlite320_mobilenet_v3_large(weights=weights).eval()
    preprocess = weights.transforms()
    categories = weights.meta["categories"]

    try:
        for seconds in TIMES_SECONDS:
            # fps 约为每秒帧数；第 0 帧是视频开始处。
            frame_index = round(seconds * fps)
            if frame_index >= frame_count:
                raise ValueError(f"{seconds}s 已超出视频时长")
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError(f"读取第 {frame_index} 帧失败")
            timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)

            # OpenCV 给的是 [高, 宽, 3] 的 BGR；PIL 图片需使用 RGB。
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            picture = Image.fromarray(rgb)
            picture.save(OUTPUT_DIR / f"frame_{seconds:02d}s.jpg")

            # preprocess 将图片转为模型需要的 [3, 高, 宽] Tensor。
            tensor = preprocess(picture)
            with torch.inference_mode():
                prediction = model([tensor])[0]
            boxes = prediction["boxes"]
            scores = prediction["scores"]
            labels = prediction["labels"]
            keep = scores >= THRESHOLD

            print(
                f"\n目标 {seconds}s → 帧 {frame_index} "
                f"(实际 {timestamp_ms / 1000:.3f}s)，"
                f"frame.shape={bgr.shape}, tensor.shape={tuple(tensor.shape)}"
            )
            print(f"boxes={tuple(boxes.shape)}, 分数≥{THRESHOLD}：{int(keep.sum())} 个")

            annotated = picture.copy()
            draw = ImageDraw.Draw(annotated)
            for box, score, label in zip(boxes[keep], scores[keep], labels[keep]):
                xyxy = box.tolist()  # [左, 上, 右, 下]，坐标对应原始图片
                name = categories[int(label)]
                print(f"  {name} {float(score):.3f} 框 {[round(x, 1) for x in xyxy]}")
                draw.rectangle(xyxy, outline="red", width=4)
                draw.text((xyxy[0], max(0, xyxy[1] - 16)), f"{name} {float(score):.2f}", fill="red")
            annotated.save(OUTPUT_DIR / f"detected_{seconds:02d}s.jpg")
    finally:
        cap.release()


if __name__ == "__main__":
    main()
