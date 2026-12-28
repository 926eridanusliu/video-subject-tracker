"""第 3 天收尾：将用户认可的修框写入已审核轨迹与预览。"""

import csv
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "work" / "day3_outputs"
VIDEO = ROOT / "work" / "basketball_sample.mp4"
APPROVED_FRAME = 114
APPROVED_BOX = (548.0, 164.0, 742.0, 580.0)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    fields, rows = read_csv(OUTPUT / "reviewed_candidate_trajectory.csv")
    corrected = [r for r in rows if int(r["frame_index"]) == APPROVED_FRAME]
    if len(rows) != 21 or len(corrected) != 1:
        raise ValueError("轨迹不是预期的 21 帧演示片段")
    row114 = corrected[0]
    actual_box = tuple(float(row114[k]) for k in ("x1", "y1", "x2", "y2"))
    if actual_box != APPROVED_BOX or row114["reviewed_status"] != "proposed_box_fix":
        raise ValueError("第 114 帧修框版本与用户审核的版本不一致")
    row114["reviewed_status"] = "user_approved_box"
    row114["box_source"] = "assistant_manual_user_approved"
    write_csv(OUTPUT / "approved_trajectory.csv", fields, rows)

    decision_fields, decisions = read_csv(OUTPUT / "review_decisions.csv")
    corrected_decisions = [d for d in decisions if int(d["frame_index"]) == APPROVED_FRAME]
    if len(decisions) != 9 or len(corrected_decisions) != 1:
        raise ValueError("审核记录与预期不一致")
    corrected_decisions[0]["box_decision"] = "user_approved_assistant_fix"
    corrected_decisions[0]["review_note"] = "user confirmed proposed blue box is acceptable"
    write_csv(OUTPUT / "approved_review_decisions.csv", decision_fields, decisions)

    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise FileNotFoundError(f"打不开视频：{VIDEO}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    preview = OUTPUT / "approved_track_preview.mp4"
    writer = cv2.VideoWriter(str(preview), cv2.VideoWriter_fourcc(*"mp4v"),
                             5.0, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("预览视频无法创建")
    try:
        for row in rows:
            frame = int(row["frame_index"])
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError(f"无法读取第 {frame} 帧")
            box = tuple(round(float(row[k])) for k in ("x1", "y1", "x2", "y2"))
            center = (round(float(row["center_x"])), round(float(row["center_y"])))
            status = row["reviewed_status"]
            color = ((255, 0, 0) if status == "user_approved_box" else
                     (0, 165, 255) if status == "user_confirmed_identity" else
                     (0, 180, 0))
            cv2.rectangle(bgr, box[:2], box[2:], color, 4)
            cv2.circle(bgr, center, 7, (0, 255, 255), -1)
            cv2.putText(bgr, f"ID 1 {status}", (max(0, box[0]), max(30, box[1] - 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(bgr, f"{row['time_s']}s frame {frame}", (30, height - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
            if frame == APPROVED_FRAME:
                cv2.imwrite(str(OUTPUT / "approved_track_114.jpg"), bgr)
            writer.write(bgr)
    finally:
        cap.release()
        writer.release()

    print("审核后轨迹：", OUTPUT / "approved_trajectory.csv")
    print("审核后预览：", preview)
    print("低分身份确认：8 帧；第 114 帧修框：用户已认可")
    print("第 114 帧中心：", (row114["center_x"], row114["center_y"]))


if __name__ == "__main__":
    main()
