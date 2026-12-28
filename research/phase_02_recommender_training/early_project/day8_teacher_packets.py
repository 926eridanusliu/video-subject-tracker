"""Prepare label-blind, numbered video snapshots for an independent visual teacher.

Only original frames and detector box coordinates enter these packets. Do not
include class names, detector scores, human decisions, or future frames.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "work/day5_online/sampled_detections.csv"
OUT = ROOT / "work/day8_teacher_blind"
CASES = [
    ("coffee_2s", "1", 2),
    ("falling_cup_2s", "2", 2),
    ("falling_cup_3s", "2", 3),
    ("animal_2s", "3", 2),
    ("street_6s", "4", 6),
    ("street_8s", "4", 8),
    ("street_14s", "4", 14),
    ("scene5_3s", "5", 3),
    ("scene6_3s", "6", 3),
]


def frame_at(path, frame_index):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video {path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"Cannot read frame {frame_index} from {path}")
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with SOURCE.open(newline="") as handle:
        all_rows = list(csv.DictReader(handle))
    videos = {r["video_id"]: r["video_file"] for r in all_rows}
    videos.update({"5": str(ROOT / "work/Flying_Birds.webm"),
                   "6": str(ROOT / "work/Clouds_Time_Lapse.webm")})
    grouped = defaultdict(list)
    for r in all_rows:
        grouped[r["video_id"], int(r["time_s"])].append(r)
    manifest = []
    for case_id, video_id, second in CASES:
        path = videos[video_id]
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        frames = []
        for moment in sorted({max(0, second - 2), max(0, second - 1), second}):
            image = frame_at(path, round(moment * fps))
            if moment == second:
                # Limit clutter to the most prominent person proposals in a busy
                # street. Detector labels select proposals here, but are hidden.
                rows = grouped[video_id, second]
                if video_id == "4":
                    rows = [r for r in rows if r["class_name"] == "person" and
                            float(r["score"]) >= .9][:12]
                elif video_id == "1":
                    rows = [r for r in rows if int(r["candidate_in_frame"]) <= 4]
                elif video_id == "2":
                    rows = [r for r in rows if int(r["candidate_in_frame"]) <= 6]
                draw = ImageDraw.Draw(image)
                font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", max(18, image.width//45))
                for row in rows:
                    x1,y1,x2,y2=(float(row[k]) for k in ("x1","y1","x2","y2"))
                    draw.rectangle((x1,y1,x2,y2), outline=(255,150,0), width=max(3,image.width//250))
                    number="#"+row["candidate_in_frame"]
                    text_bbox=draw.textbbox((0,0),number,font=font)
                    text_w=text_bbox[2]-text_bbox[0]
                    text_h=text_bbox[3]-text_bbox[1]
                    tx=max(0,min(image.width-text_w-6,int(x1)))
                    ty=max(0,int(y1)-text_h-8)
                    draw.rectangle((tx,ty,tx+text_w+6,ty+text_h+6),fill=(10,10,10))
                    draw.text((tx+3,ty+2),number,font=font,fill=(255,255,255))
                candidate_ids=[row["candidate_in_frame"] for row in rows]
            filename=f"{case_id}_t{moment:02d}.jpg"
            image.save(OUT/filename,quality=88)
            frames.append({"second":moment,"file":filename,"candidate_ids":candidate_ids if moment==second else []})
        manifest.append({"case_id":case_id,"video_file":path,"observed_until_s":second,
                         "frames":frames,"recommendation_options":["numbered candidates","none","uncertain"]})
    (OUT/"blind_manifest.json").write_text(json.dumps(manifest,indent=2))
    print(f"Prepared {len(manifest)} label-blind checkpoints at {OUT}")


if __name__ == "__main__":
    main()
