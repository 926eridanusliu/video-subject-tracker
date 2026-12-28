"""第 4 天第 1 步：比较原始人物框与第 3 天人工复核的参考框。"""

import csv
from math import hypot
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parent
PREDICTIONS = ROOT / "work" / "day3_outputs" / "provisional_trajectory.csv"
REFERENCE = ROOT / "day4_reference_boxes.csv"
OUTPUT = ROOT / "work" / "day4" / "baseline_per_frame.csv"
SCORE_THRESHOLD = 0.5


def read_by_frame(path):
    with path.open(newline="", encoding="utf-8") as file:
        return {int(row["frame_index"]): row for row in csv.DictReader(file)}


def box_from(row):
    return tuple(float(row[name]) for name in ("x1", "y1", "x2", "y2"))


def area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def iou(a, b):
    overlap_box = (max(a[0], b[0]), max(a[1], b[1]),
                   min(a[2], b[2]), min(a[3], b[3]))
    intersection = area(overlap_box)
    union = area(a) + area(b) - intersection
    return intersection / union if union else 0.0


def center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def main():
    original = read_by_frame(PREDICTIONS)
    reference = read_by_frame(REFERENCE)
    if len(original) != 21 or original.keys() != reference.keys():
        raise ValueError("原始检测与人工复核数据的帧编号不一致")

    rows = []
    for frame in sorted(reference):
        prediction = original[frame]
        predicted_box = box_from(prediction)
        reference_box = box_from(reference[frame])
        cx, cy = center(predicted_box)
        rx, ry = center(reference_box)
        score = float(prediction["score"])
        rows.append({
            "frame_index": frame,
            "time_s": prediction["time_s"],
            "person_score": f"{score:.3f}",
            "passes_0_5": "yes" if score >= SCORE_THRESHOLD else "no",
            "reference_quality": reference[frame]["reference_quality"],
            "box_iou": f"{iou(predicted_box, reference_box):.3f}",
            "center_error_px": f"{hypot(cx - rx, cy - ry):.2f}",
        })

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    adjusted = [r for r in rows if r["reference_quality"] == "assistant_adjustment_for_review"]
    ious = [float(r["box_iou"]) for r in adjusted]
    errors = [float(r["center_error_px"]) for r in adjusted]
    print(f"样本：{len(rows)} 帧；分数≥0.5：{sum(r['passes_0_5'] == 'yes' for r in rows)} 帧")
    print(f"原模型有明显漏框、经人工调整：{len(adjusted)} 帧")
    print(f"这 {len(adjusted)} 帧的原模型框对参考框：平均 IoU={mean(ious):.3f}，中位数={median(ious):.3f}")
    print(f"这 {len(adjusted)} 帧的框中心偏差：平均 {mean(errors):.1f} px，中位数 {median(errors):.1f} px")
    print(f"这 {len(adjusted)} 帧中 IoU≥0.5：{sum(v >= 0.5 for v in ious)}；IoU≥0.75：{sum(v >= 0.75 for v in ious)}")
    for frame in (24, 84, 114):
        row = next(r for r in rows if r["frame_index"] == frame)
        print(f"第 {frame} 帧：IoU={row['box_iou']}，中心偏差={row['center_error_px']} px")
    print(f"逐帧结果：{OUTPUT}")
    print("注意：7 帧的参考框沿用了原模型框，整体平均 IoU 会偏高。")


if __name__ == "__main__":
    main()
