"""第 4 天：比较两种检测模型。默认三帧；--all 扩展到全部 21 帧。"""

import argparse
import csv
from math import hypot
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import cv2
import torch
from PIL import Image, ImageDraw
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    SSDLite320_MobileNet_V3_Large_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
    ssdlite320_mobilenet_v3_large,
)


ROOT = Path(__file__).resolve().parent
VIDEO = ROOT / "work" / "basketball_sample.mp4"
REFERENCE = ROOT / "day4_reference_boxes.csv"
OUTPUT = ROOT / "work" / "day4"
FRAMES = (24, 84, 114)  # 跑动、起跳、之前需要修框的三个例子。
FIELDS = ("frame_index", "model", "person_score", "box_iou", "center_error_px",
          "inference_seconds", "x1", "y1", "x2", "y2")


def area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def iou(a, b):
    overlap = [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]
    shared = area(overlap)
    union = area(a) + area(b) - shared
    return shared / union if union else 0.0


def center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def load_frames(frames):
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise FileNotFoundError(f"无法打开视频：{VIDEO}")
    images = {}
    try:
        for frame in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError(f"第 {frame} 帧读取失败")
            images[frame] = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    return images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="比较参考表中的全部 21 帧")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with REFERENCE.open(newline="", encoding="utf-8") as file:
        reference = {int(row["frame_index"]): row for row in csv.DictReader(file)}
    frames = sorted(reference) if args.all else FRAMES
    images = load_frames(frames)
    rows = []
    # 固定在 CPU 上计时，避免两种模型落在不同设备使速度对比失真。
    device = torch.device("cpu")
    print("计时设备：CPU；首次运行新模型会下载官方预训练权重。")
    choices = (
        ("ssdlite", ssdlite320_mobilenet_v3_large,
         SSDLite320_MobileNet_V3_Large_Weights.DEFAULT),
        ("fasterrcnn", fasterrcnn_mobilenet_v3_large_fpn,
         FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT),
    )
    for model_name, build_model, weights in choices:
        print(f"\n加载 {model_name} ...")
        model = build_model(weights=weights).to(device).eval()
        person_label = weights.meta["categories"].index("person")
        preprocess = weights.transforms()
        for frame in frames:
            picture = images[frame]
            tensor = preprocess(picture).to(device)
            t0 = perf_counter()
            with torch.inference_mode():
                prediction = model([tensor])[0]
            elapsed = perf_counter() - t0
            people = torch.where(prediction["labels"] == person_label)[0]
            if len(people) == 0:
                print(f"第 {frame} 帧：没有返回 person 候选，用空值记录")
                rows.append({"frame_index": frame, "model": model_name,
                             "person_score": "", "box_iou": "", "center_error_px": "",
                             "inference_seconds": f"{elapsed:.3f}",
                             **{name: "" for name in ("x1", "y1", "x2", "y2")}})
                continue
            # 画面中只有一个主要人物；两种模型都用最高分 person 候选。
            index = int(people[prediction["scores"][people].argmax()])
            box = prediction["boxes"][index].tolist()
            ref = [float(reference[frame][key]) for key in ("x1", "y1", "x2", "y2")]
            x, y = center(box)
            rx, ry = center(ref)
            score = float(prediction["scores"][index])
            box_iou = iou(box, ref)
            distance = hypot(x - rx, y - ry)
            print(f"第 {frame} 帧：score={score:.3f}，IoU={box_iou:.3f}，"
                  f"中心差={distance:.1f}px，推理={elapsed:.2f}s")
            rows.append({
                "frame_index": frame, "model": model_name,
                "person_score": f"{score:.3f}", "box_iou": f"{box_iou:.3f}",
                "center_error_px": f"{distance:.2f}",
                "inference_seconds": f"{elapsed:.3f}",
                **{name: f"{value:.2f}" for name, value in zip(("x1", "y1", "x2", "y2"), box)},
            })
            if frame in FRAMES:  # 全 21 帧只保存三张代表性图片，避免图片泛滥。
                image = picture.copy()
                draw = ImageDraw.Draw(image)
                draw.rectangle(ref, outline="blue", width=5)
                draw.rectangle(box, outline="red", width=4)
                image.save(OUTPUT / f"{model_name}_frame_{frame:03d}.jpg")
        del model

    filename = "model_trial_21frames.csv" if args.all else "model_trial_3frames.csv"
    with (OUTPUT / filename).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n逐帧结果已保存到 work/day4/{filename}")
    if args.all:
        print("\n人工调整的 13 帧（参考框未沿用原框）与全部 21 帧：")
        for model_name, _, _ in choices:
            model_rows = [row for row in rows if row["model"] == model_name]
            corrected = [row for row in model_rows if reference[row["frame_index"]][
                "reference_quality"] == "assistant_adjustment_for_review"]
            for title, subset in (("人工调整 13 帧", corrected), ("全部 21 帧", model_rows)):
                valid = [row for row in subset if row["box_iou"] != ""]
                if valid:
                    print(f"{model_name} {title}：检出 {len(valid)}/{len(subset)}，"
                          f"平均 IoU={mean(float(row['box_iou']) for row in valid):.3f}，"
                          f"中心差平均={mean(float(row['center_error_px']) for row in valid):.1f}px，"
                          f"IoU≥0.75：{sum(float(row['box_iou']) >= .75 for row in valid)}")
            print(f"{model_name}：单帧推理耗时中位数="
                  f"{median(float(row['inference_seconds']) for row in model_rows):.3f}s")
        print("注意：7 帧参考框沿用了 SSDLite 的框，全部 21 帧均值偏向 SSDLite。")
    else:
        print("只有 3 帧，速度和质量结论都需要在更多视频上验证。")


if __name__ == "__main__":
    main()
