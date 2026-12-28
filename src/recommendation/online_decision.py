"""Causal checkpoint replay: only model decisions create tracks.

Reads the trained editorial model and frozen features. Human labels and later
review boxes are never consulted by this replay; they are joined only in the
separate training-fit table.
"""
import csv
from collections import defaultdict

import cv2
import torch

from src.recommendation.editorial_model import EditorialNet, NEW_FILE, OUT, WORK, dedupe_selected, write_csv


def overlap(a,b):
    x1=max(a[0],b[0]);y1=max(a[1],b[1]);x2=min(a[2],b[2]);y2=min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    aa=max(0,a[2]-a[0])*max(0,a[3]-a[1]);bb=max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return inter/(aa+bb-inter) if aa+bb>inter else 0.


def frame(cap,i):
    cap.set(cv2.CAP_PROP_POS_FRAMES,i);ok,bgr=cap.read()
    if not ok:raise RuntimeError(f"frame {i} unavailable")
    h,w=bgr.shape[:2];s=min(1.,960/max(h,w))
    return cv2.resize(bgr,(round(w*s),round(h*s))) if s<1 else bgr


def output(net,d):
    fs=d["features"]
    if fs:
        a,b,c,g=(torch.stack([x[i] for x in fs]) for i in range(4))
    else:
        a=torch.zeros(1,1024);b=torch.zeros(1,1024);c=d["scene"][None];g=torch.zeros(1,10)
    with torch.inference_mode():scores,branch=net(a,b,c,g,has_candidates=bool(fs))
    p=branch.softmax(0);status=["recommend","none","invalid_candidate","out_of_scope"][int(p.argmax())]
    if float(p.max())<.5:status="uncertain"
    chosen=dedupe_selected(d["items"],scores.sigmoid().tolist()) if status=="recommend" else []
    if status=="recommend" and not chosen:status="uncertain"
    if len(chosen)>5:status="uncertain";chosen=[]
    return status,chosen


def main():
    net=EditorialNet();net.load_state_dict(torch.load(OUT/"editorial_v1.pt",map_location="cpu",weights_only=False)["state_dict"]);net.eval()
    data=torch.load(OUT/"frozen_editorial_features.pt",map_location="cpu",weights_only=False)
    groups=defaultdict(list)
    for d in data:
        if d["video"] in NEW_FILE:groups[d["video"]].append(d)
    rows=[]
    for video_id,cases in sorted(groups.items()):
        cap=cv2.VideoCapture(str(WORK/NEW_FILE[video_id]));fps=cap.get(cv2.CAP_PROP_FPS)
        tracks=[];next_id=1;last_i=None
        for d in sorted(cases,key=lambda x:int(x["case"].split("_")[1][:-1])):
            t=int(d["case"].split("_")[1][:-1]);idx=round(t*fps)
            if last_i is not None:
                cap.set(cv2.CAP_PROP_POS_FRAMES,last_i)
                for k in range(last_i+1,idx+1):
                    ok,bgr=cap.read()
                    if not ok:raise RuntimeError(f"Could not advance {video_id} at {k}")
                    h,w=bgr.shape[:2];s=min(1.,960/max(h,w));im=cv2.resize(bgr,(round(w*s),round(h*s))) if s<1 else bgr
                    for tr in tracks:
                        if tr["alive"]:
                            good,box=tr["tracker"].update(im)
                            tr["alive"]=bool(good)
                            if good:tr["box"]=(box[0],box[1],box[0]+box[2],box[1]+box[3])
            else:im=frame(cap,idx)
            status,selected=output(net,d)
            matched=[]
            for tr in tracks:
                if not tr["alive"]:continue
                ranked=sorted(((overlap(tr["box"],z["box"]),z["id"]) for z in d["items"]),reverse=True)
                best=ranked[0] if ranked else (0,"")
                matched.append(f"{tr['id']}->{best[1] if best[0]>=.05 else '?'}:{best[0]:.3f}")
            # Only the model's current decision can start a new track.
            for z in selected:
                if any(m.split("->")[1].split(":")[0]==z["id"] for m in matched):continue
                b=z["box"];seed=tuple(round(x) for x in (b[0],b[1],b[2]-b[0],b[3]-b[1]))
                tracker=cv2.TrackerMIL_create();tracker.init(im,seed)
                tracks.append({"id":f"{video_id}_T{next_id:02d}","tracker":tracker,"box":b,"alive":True})
                next_id+=1
            online_ids=[m.split("->")[1].split(":")[0] for m in matched if "->?:" not in m]
            online_ids+= [z["id"] for z in selected if z["id"] not in online_ids]
            rows.append({"video_id":video_id,"case_id":d["case"],"time_s":t,"model_first_decision":status,
                         "model_new_ids":";".join(z["id"] for z in selected),"online_recommended_candidate_ids":";".join(dict.fromkeys(online_ids)),
                         "online_active_tracks":";".join(tr["id"] for tr in tracks if tr["alive"]),"history_matches":";".join(matched),
                         "note":"causal replay from model outputs; no reviewed IDs or boxes used"})
            last_i=idx
        cap.release()
    write_csv(OUT/"online_replay.csv",rows,list(rows[0]))
    for r in rows:print(r["case_id"],r["model_first_decision"],r["online_recommended_candidate_ids"],r["history_matches"],flush=True)


if __name__=="__main__":main()
