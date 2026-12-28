"""Prepare a second blind batch using the user's bird, small-animal and moon clips."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
from PIL import ImageDraw, ImageFont

from day8_teacher_packets import frame_at

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "work/day8_teacher_blind_extra"
SOURCE = ROOT / "work/day5_candidates/sampled_detections.csv"
CASES = [("close_birds_2s", "2", 2), ("small_animal_2s", "3", 2),
         ("moon_2s", "4", 2)]


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with SOURCE.open(newline="") as h:
        rows=list(csv.DictReader(h))
    paths={r["video_id"]:r["video_file"] for r in rows}
    grouped=defaultdict(list)
    for r in rows:
        grouped[(r["video_id"],int(r["time_s"]))].append(r)
    manifest=[]
    for case_id,vid,second in CASES:
        path=paths[vid]
        cap=cv2.VideoCapture(path);fps=cap.get(cv2.CAP_PROP_FPS);cap.release()
        frames=[]
        for t in (0,1,2):
            image=frame_at(path,round(fps*t))
            ids=[]
            if t==second:
                draw=ImageDraw.Draw(image)
                font=ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf",max(18,image.width//45))
                for r in grouped[(vid,t)]:
                    box=tuple(float(r[k]) for k in ("x1","y1","x2","y2"))
                    draw.rectangle(box,outline=(255,150,0),width=max(3,image.width//250))
                    label="#"+r["candidate_in_frame"]
                    x=max(0,min(int(box[0]),image.width-70));y=max(0,int(box[1])-30)
                    draw.rectangle((x,y,x+58,y+32),fill=(10,10,10))
                    draw.text((x+2,y),label,font=font,fill="white")
                    ids.append(r["candidate_in_frame"])
            name=f"{case_id}_t{t:02d}.jpg"
            image.save(OUT/name,quality=88)
            frames.append({"second":t,"file":name,"candidate_ids":ids})
        manifest.append({"case_id":case_id,"video_file":path,"observed_until_s":second,
                         "frames":frames,"recommendation_options":["numbered candidates","none","uncertain"]})
    (OUT/"blind_manifest.json").write_text(json.dumps(manifest,indent=2))
    print("Prepared",len(manifest),"additional blind cases")


if __name__=="__main__":main()
