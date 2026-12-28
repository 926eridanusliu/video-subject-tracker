"""Postprocess immutable raw first-pass CSV into complete previews and summary."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
from PIL import Image, ImageDraw

HERE=Path(__file__).resolve().parent
RAW=HERE/"raw_first_pass_predictions.csv"
SCHEDULE=json.loads((HERE/"frozen_versions_and_schedule.json").read_text())

def split_ids(value):
    return [x for x in value.split(";") if x]

def main():
    with RAW.open(newline="",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    groups=defaultdict(list)
    for row in rows:groups[row["video_id"]].append(row)
    summaries=[]
    for video in SCHEDULE["videos"]:
        vid=video["video_id"];rr=groups[vid]
        if len(rr)!=len(video["checkpoint_frame_indices"]):
            raise RuntimeError(f"Missing checkpoint rows for {vid}")
        contact=[]
        mp4=HERE/f"preview_{vid}_all_checkpoints.mp4"
        writer=cv2.VideoWriter(str(mp4),cv2.VideoWriter_fourcc(*"mp4v"),1,(540,960))
        if not writer.isOpened():raise RuntimeError(f"Cannot write {mp4}")
        for row in rr:
            path=HERE/row["preview_file"] if row["preview_file"] else None
            if path and path.exists():
                bgr=cv2.imread(str(path))
                h,w=bgr.shape[:2]
                if w!=540 or h!=960:
                    canvas=255*__import__("numpy").ones((960,540,3),dtype="uint8")
                    s=min(540/w,960/h);im=cv2.resize(bgr,(round(w*s),round(h*s)))
                    y=(960-im.shape[0])//2;x=(540-im.shape[1])//2;canvas[y:y+im.shape[0],x:x+im.shape[1]]=im
                    bgr=canvas
            else:
                bgr=__import__("numpy").zeros((960,540,3),dtype="uint8")
                cv2.putText(bgr,f"{vid} {row['time_s']}s",(18,70),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2)
                cv2.putText(bgr,"CHECKPOINT ERROR / NO PREVIEW",(18,120),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,170,255),2)
            writer.write(bgr)
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            thumb=Image.fromarray(rgb);thumb.thumbnail((220,390))
            contact.append((row["time_s"],row["decision"],thumb.copy()))
        writer.release()
        cols=4;cell_w=235;cell_h=430
        sheet=Image.new("RGB",(cols*cell_w,((len(contact)+cols-1)//cols)*cell_h),"white")
        draw=ImageDraw.Draw(sheet)
        for i,(t,decision,im) in enumerate(contact):
            x=(i%cols)*cell_w;y=(i//cols)*cell_h
            draw.text((x+4,y+4),f"{t}s {decision}",fill="black")
            sheet.paste(im,(x+4,y+27))
        sheet.save(HERE/f"contact_{vid}_all_checkpoints.jpg",quality=90)
        first=next((r for r in rr if r["decision"]=="recommend"),None)
        online_first=next((r for r in rr if split_ids(r["online_recommended_candidate_ids"])),None)
        later=rr[rr.index(online_first):] if online_first else []
        associations=defaultdict(list)
        for r in rr:
            for entry in split_ids(r["history_matches"]):
                track,rest=entry.split("->",1);candidate=rest.split(":",1)[0]
                if candidate!="?":associations[track].append((r["time_s"],candidate))
        switches={track:seq for track,seq in associations.items() if len(set(cid for _,cid in seq))>1}
        summaries.append({"video_id":vid,"checkpoints":len(rr),"decision_counts":dict(Counter(r["decision"] for r in rr)),
            "first_model_recommend_s":first["time_s"] if first else None,
            "first_online_candidate_s":online_first["time_s"] if online_first else None,
            "final_checkpoint_s":rr[-1]["time_s"],"final_model_decision":rr[-1]["decision"],
            "final_online_candidate_ids":split_ids(rr[-1]["online_recommended_candidate_ids"]),
            "final_active_track_ids":split_ids(rr[-1]["active_track_ids"]),
            "checkpoints_after_first_without_online_candidate":[r["time_s"] for r in later if not split_ids(r["online_recommended_candidate_ids"])],
            "tracking_loss_events":[{"time_s":r["time_s"],"ids":split_ids(r["tracking_lost_ids"])} for r in rr if r["tracking_lost_ids"]],
            "checkpoint_errors":[{"time_s":r["time_s"],"error":r["error"]} for r in rr if r["error"]],
            "track_to_candidate_id_changes":switches,
            "interpretation_limit":"Candidate IDs can reorder; a changed candidate ID alone does not prove object-identity switching."})
    result={"raw_csv_sha256":hashlib.sha256(RAW.read_bytes()).hexdigest(),"video_summaries":summaries,
        "note":"First pass only. No human ground truth, no accuracy calculation, no model or threshold updates."}
    (HERE/"output_summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=="__main__":main()
