"""第 5 天第 1 步：从输入视频每秒抽一帧，列出待人工检查的物体候选。

运行：.venv/bin/python day5_step1_detect.py work/basketball_sample.mp4 [其他视频...]
这里只做检测，不自动把相邻框视为同一物体，也不生成训练标签。
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
import torch
from PIL import Image
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "work" / "day5_candidates"
FIELDS = ("video_id", "video_file", "time_s", "frame_index", "candidate_in_frame",
          "class_name", "score", "x1", "y1", "x2", "y2", "preview_file")


def sample_video(path, video_id, model, weights, score_threshold, max_seconds, output):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"视频打不开：{path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or frame_count <= 0:
        cap.release()
        raise ValueError(f"视频帧率或帧数异常：{path}")
    rows = []
    sampled = 0
    try:
        for second in range(min(max_seconds, int((frame_count - 1) / fps) + 1)):
            frame_index = round(second * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, bgr = cap.read()
            if not ok:
                break
            sampled += 1
            image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            with torch.inference_mode():
                detections = model([weights.transforms()(image)])[0]
            preview_name = f"video_{video_id:02d}_t{second:02d}.jpg"
            rank = 0
            for box, label, score in zip(detections["boxes"], detections["labels"],
                                         detections["scores"]):
                if float(score) < score_threshold:
                    break  # 检测结果按分数排序。
                rank += 1
                x1, y1, x2, y2 = box.tolist()
                class_name = weights.meta["categories"][int(label)]
                rows.append({
                    "video_id": video_id, "video_file": str(path), "time_s": second,
                    "frame_index": frame_index, "candidate_in_frame": rank,
                    "class_name": class_name, "score": f"{float(score):.3f}",
                    "x1": f"{x1:.1f}", "y1": f"{y1:.1f}",
                    "x2": f"{x2:.1f}", "y2": f"{y2:.1f}",
                    "preview_file": preview_name,
                })
                cv2.rectangle(bgr, (round(x1), round(y1)), (round(x2), round(y2)),
                              (0, 200, 255), 3)
                caption = f"#{rank} {class_name} {float(score):.2f}"
                cv2.putText(bgr, caption, (max(0, round(x1)), max(25, round(y1) - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 0, 0), 4)
                cv2.putText(bgr, caption, (max(0, round(x1)), max(25, round(y1) - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2)
            cv2.imwrite(str(output / preview_name), bgr)
    finally:
        cap.release()
    return sampled, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="+", type=Path, help="本机视频路径")
    parser.add_argument("--score", type=float, default=0.4, help="候选最低分，默认 0.4")
    parser.add_argument("--seconds", type=int, default=12, help="每段最多处理秒数，默认 12")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="输出目录，默认 work/day5_candidates")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights).eval()
    all_rows = []
    for video_id, path in enumerate(args.videos, start=1):
        sampled, rows = sample_video(path.resolve(), video_id, model, weights,
                                     args.score, args.seconds, output)
        all_rows.extend(rows)
        print(f"视频 {video_id}: {path.name}；抽帧 {sampled}；候选框 {len(rows)}；"
              f"类别 {dict(Counter(row['class_name'] for row in rows))}")
    csv_path = output / "sampled_detections.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"候选框明细：{csv_path}")
    print("图片中的 # 编号只在当前画面有效；相邻帧是否同一物体要人工核对。")


if __name__ == "__main__":
    main()
