"""第 3 天第 5 步：应用用户的身份审核，提出第 114 帧的人工修框。"""

import csv
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parent
VIDEO = ROOT / "work" / "basketball_sample.mp4"
OUTPUT = ROOT / "work" / "day3_outputs"

# 用户确认两段橙框仍是同一个人。审核的是身份，不代表逐像素认可所有模型框。
USER_ACCEPTED_IDENTITY = {36, 42, 48, 54, 72, 78, 84, 90}
# 用户指出第 114 帧框漏腿脚。下列坐标是助手依据画面给出的修正建议，待用户看图核对。
PROPOSED_BOX_FIXES = {114: (548.0, 164.0, 742.0, 580.0)}
RESULT_FIELDS = ("time_s", "frame_index", "track_id", "reviewed_status", "box_source",
                 "original_model_score", "iou_with_previous", "x1", "y1", "x2", "y2",
                 "center_x", "center_y")
DECISION_FIELDS = ("time_s", "frame_index", "reason", "identity_decision", "box_decision",
                   "original_model_score", "original_iou", "proposed_box", "review_note")


def box_area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def iou(a, b):
    intersection = [max(a[0], b[0]), max(a[1], b[1]),
                    min(a[2], b[2]), min(a[3], b[3])]
    overlap = box_area(intersection)
    union = box_area(a) + box_area(b) - overlap
    return overlap / union if union > 0 else 0.0


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    original = read_csv(OUTPUT / "provisional_trajectory.csv")
    review_queue = read_csv(OUTPUT / "review_queue.csv")
    expected = USER_ACCEPTED_IDENTITY | set(PROPOSED_BOX_FIXES)
    queued = {int(row["frame_index"]) for row in review_queue}
    if queued != expected or len(review_queue) != len(expected):
        raise ValueError("检查清单与本次用户审核的帧编号不一致，停止写入")

    decisions = []
    for item in review_queue:
        frame = int(item["frame_index"])
        corrected = PROPOSED_BOX_FIXES.get(frame)
        decisions.append({
            "time_s": item["time_s"], "frame_index": frame, "reason": item["reason"],
            "identity_decision": "same_person_user_confirmed",
            "box_decision": "assistant_proposed_fix" if corrected else "retain_model_proposal",
            "original_model_score": item["score"], "original_iou": item["iou"],
            "proposed_box": "" if corrected is None else str(corrected),
            "review_note": "user says box needs fixing; inspect proposed image" if corrected else
                           "user confirmed identity; box remains a model proposal",
        })

    results = []
    previous_box = None
    for old in original:
        frame = int(old["frame_index"])
        if not old["track_id"]:
            raise ValueError(f"第 {frame} 帧没有临时 ID，需另行处理")
        model_box = tuple(float(old[k]) for k in ("x1", "y1", "x2", "y2"))
        box = PROPOSED_BOX_FIXES.get(frame, model_box)
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        status = ("proposed_box_fix" if frame in PROPOSED_BOX_FIXES else
                  "user_confirmed_identity" if frame in USER_ACCEPTED_IDENTITY else
                  "model_match")
        results.append({
            "time_s": old["time_s"], "frame_index": frame, "track_id": 1,
            "reviewed_status": status,
            "box_source": "assistant_manual_proposal" if frame in PROPOSED_BOX_FIXES else "model",
            # 114 帧的分数属于原始模型框，不是人工修正框的新分数。
            "original_model_score": old["score"],
            "iou_with_previous": "" if previous_box is None else f"{iou(previous_box, box):.3f}",
            "x1": f"{box[0]:.2f}", "y1": f"{box[1]:.2f}",
            "x2": f"{box[2]:.2f}", "y2": f"{box[3]:.2f}",
            "center_x": f"{cx:.2f}", "center_y": f"{cy:.2f}",
        })
        previous_box = box

    write_csv(OUTPUT / "review_decisions.csv", DECISION_FIELDS, decisions)
    write_csv(OUTPUT / "reviewed_candidate_trajectory.csv", RESULT_FIELDS, results)

    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise FileNotFoundError(f"打不开视频：{VIDEO}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    preview = OUTPUT / "reviewed_candidate_preview.mp4"
    writer = cv2.VideoWriter(str(preview), cv2.VideoWriter_fourcc(*"mp4v"),
                             5.0, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("无法生成预览视频")
    try:
        for row in results:
            frame = int(row["frame_index"])
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError(f"读取第 {frame} 帧失败")
            box = tuple(round(float(row[k])) for k in ("x1", "y1", "x2", "y2"))
            center = (round(float(row["center_x"])), round(float(row["center_y"])))
            status = row["reviewed_status"]
            color = ((255, 0, 0) if status == "proposed_box_fix" else
                     (0, 165, 255) if status == "user_confirmed_identity" else
                     (0, 180, 0))  # BGR：蓝=建议修框，橙=用户确认身份，绿=模型关联。
            cv2.rectangle(bgr, box[:2], box[2:], color, 4)
            cv2.circle(bgr, center, 7, (0, 255, 255), -1)
            cv2.putText(bgr, f"ID 1 {status}", (max(0, box[0]), max(30, box[1] - 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(bgr, f"{row['time_s']}s frame {frame}", (30, height - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
            if frame in (36, 84, 114):
                cv2.imwrite(str(OUTPUT / f"reviewed_{frame:03d}.jpg"), bgr)
            writer.write(bgr)
    finally:
        cap.release()
        writer.release()

    corrected = next(row for row in results if int(row["frame_index"]) == 114)
    following = next(row for row in results if int(row["frame_index"]) == 120)
    print("用户确认身份的低分帧：", sorted(USER_ACCEPTED_IDENTITY))
    print("第 114 帧建议修框：", PROPOSED_BOX_FIXES[114],
          "中心", (corrected["center_x"], corrected["center_y"]),
          "相对上一帧 IoU", corrected["iou_with_previous"])
    print("第 120 帧与修框后的上一帧 IoU：", following["iou_with_previous"])
    print("已生成：", preview, OUTPUT / "reviewed_candidate_trajectory.csv",
          OUTPUT / "review_decisions.csv", sep="\n")


if __name__ == "__main__":
    main()
