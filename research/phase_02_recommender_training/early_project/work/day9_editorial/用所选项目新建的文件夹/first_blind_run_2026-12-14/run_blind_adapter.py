"""First blind replay of three new complete videos; input-path adapter only.

Reads frozen_versions_and_schedule.json. Refuses to overwrite the raw CSV.
No training labels, reviewer boxes, weight updates, or threshold selection.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import torch
from PIL import Image
from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_FPN_Weights, fasterrcnn_mobilenet_v3_large_fpn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from day6_visual_features import encode_frame
from day8_pretrained_ranker import candidate_geometry
from day9_editorial_train import EditorialNet, dedupe_selected
from day9_editorial_online import output as frozen_decision, overlap

SCHEDULE = json.loads((HERE / "frozen_versions_and_schedule.json").read_text())
FIELDS = ["video_id", "checkpoint_id", "time_s", "frame_index", "read_status", "decision",
          "branch_scores_uncalibrated", "candidate_scores_uncalibrated", "recommended_candidate_ids",
          "online_recommended_candidate_ids", "active_track_ids", "active_track_boxes_xyxy",
          "history_matches", "tracking_lost_ids", "candidate_count", "candidates_json", "preview_file", "error"]


def log(message):
    with (HERE / "run.log").open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now(timezone.utc).isoformat()} {message}\n")
        f.flush()
    print(message, flush=True)


def resized(bgr):
    h, w = bgr.shape[:2]
    scale = min(1., 960 / max(h, w))
    return cv2.resize(bgr, (round(w * scale), round(h * scale))) if scale < 1 else bgr


def detector_candidates(pred):
    items = []
    for box, score in zip(pred["boxes"], pred["scores"]):
        if float(score) < .25 or len(items) >= 8:
            break
        b = [float(v) for v in box.tolist()]
        if any(overlap(b, prior["box"]) >= .8 for prior in items):
            continue
        items.append({"id": str(len(items) + 1), "box": b, "score": float(score)})
    return items


def causal_history(box, current_area, width, height, t, past):
    cx = (box[0] + box[2]) / (2 * width)
    cy = (box[1] + box[3]) / (2 * height)
    matched = []
    for pt, prev_box in past:
        pcx = (prev_box[0] + prev_box[2]) / (2 * width)
        pcy = (prev_box[1] + prev_box[3]) / (2 * height)
        if ((cx - pcx)**2 + (cy - pcy)**2)**.5 < .12:
            prev_area = max(0., prev_box[2]-prev_box[0]) * max(0., prev_box[3]-prev_box[1]) / (width*height)
            matched.append((pt, prev_area))
    if not matched:
        return [0., 0., current_area, 0.]
    return [min(1., (t-min(x[0] for x in matched))/20),
            min(1., len(set(x[0] for x in matched))/5),
            max([current_area]+[x[1] for x in matched]), 1.]


def make_features(detector, weights, bgr, items, t, past):
    image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    width, height = image.size
    boxes = [z["box"] for z in items]
    rows = [dict(zip(("x1", "y1", "x2", "y2"), b)) for b in boxes]
    with torch.inference_mode():
        vectors = encode_frame(detector, weights, image, rows)
    scene = vectors[-1]
    features = []
    for j, z in enumerate(items):
        geom = candidate_geometry(z["box"], boxes, z["score"], width, height)
        hist = causal_history(z["box"], geom[0], width, height, t, past)
        features.append((vectors[2*j], vectors[2*j+1], scene, torch.tensor(geom+hist, dtype=torch.float32)))
    return {"items": items, "features": features, "scene": scene}


def raw_scores(net, data):
    fs = data["features"]
    if fs:
        a, b, c, g = (torch.stack([x[i] for x in fs]) for i in range(4))
    else:
        a=torch.zeros(1,1024); b=torch.zeros(1,1024); c=data["scene"][None]; g=torch.zeros(1,10)
    with torch.inference_mode():
        logits, branch = net(a,b,c,g,has_candidates=bool(fs))
    return logits.sigmoid().tolist()[:len(fs)], branch.softmax(0).tolist()


def preview(video_dir, checkpoint_id, frame, items, new_ids, tracks, decision, time_s):
    canvas = frame.copy()
    for z in items:
        x1,y1,x2,y2 = map(round,z["box"])
        color = (0,220,0) if z["id"] in new_ids else (0,155,255)
        cv2.rectangle(canvas,(x1,y1),(x2,y2),color,2)
        cv2.putText(canvas,f"#{z['id']}",(max(0,x1),max(18,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2)
    for tr in tracks:
        if tr["alive"]:
            x1,y1,x2,y2=map(round,tr["box"])
            cv2.rectangle(canvas,(x1,y1),(x2,y2),(255,110,50),2)
            cv2.putText(canvas,tr["id"],(max(0,x1),min(canvas.shape[0]-5,y2+18)),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,110,50),2)
    cv2.rectangle(canvas,(0,0),(canvas.shape[1],44),(0,0,0),-1)
    cv2.putText(canvas,f"{time_s:.2f}s {decision} green=new blue=track",(8,29),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
    name=f"{checkpoint_id}.jpg"
    cv2.imwrite(str(video_dir/name),canvas)
    return name


def main():
    raw = HERE / "raw_first_pass_predictions.csv"
    if raw.exists():
        raise SystemExit("Refusing to overwrite raw first-pass predictions")
    torch.set_num_threads(4)
    checkpoint=torch.load(ROOT/"work/day9_editorial/editorial_v1.pt",map_location="cpu",weights_only=False)
    net=EditorialNet().eval();net.load_state_dict(checkpoint["state_dict"])
    weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    detector=fasterrcnn_mobilenet_v3_large_fpn(weights=weights).eval().cpu()
    detector.requires_grad_(False)
    log("START first blind pass: frozen weights and fixed checkpoints")
    with raw.open("x",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,fieldnames=FIELDS);writer.writeheader();file.flush();os.fsync(file.fileno())
        for video in SCHEDULE["videos"]:
            vid=video["video_id"];path=Path(video["path"])
            video_dir=HERE/"previews"/vid;video_dir.mkdir(parents=True,exist_ok=True)
            cap=cv2.VideoCapture(str(path))
            indices=set(video["checkpoint_frame_indices"])
            tracks=[];next_track=1;past=[]
            log(f"VIDEO {vid} frames={video['frame_count']} fps={video['fps']} checkpoints={len(indices)}")
            try:
                for frame_i in range(video["frame_count"]):
                    ok, original=cap.read()
                    if not ok:
                        log(f"READ_FAILURE {vid} frame={frame_i}")
                        for remaining in sorted(i for i in indices if i>=frame_i):
                            row=dict.fromkeys(FIELDS,"")
                            row.update(video_id=vid,checkpoint_id=f"{vid}_f{remaining:06d}",time_s=f"{remaining/video['fps']:.3f}",frame_index=remaining,read_status="failed",decision="uncertain",error=f"frame {frame_i} unreadable")
                            writer.writerow(row);file.flush();os.fsync(file.fileno())
                        break
                    frame=resized(original)
                    lost=[]
                    if frame_i:
                        for tr in tracks:
                            if tr["alive"]:
                                good, box=tr["tracker"].update(frame)
                                tr["alive"]=bool(good)
                                if good: tr["box"]=(box[0],box[1],box[0]+box[2],box[1]+box[3])
                                else: lost.append(tr["id"])
                    if frame_i not in indices:
                        continue
                    t=frame_i/video["fps"]
                    case=f"{vid}_f{frame_i:06d}"
                    try:
                        with torch.inference_mode():
                            pred=detector([weights.transforms()(Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)))])[0]
                        items=detector_candidates(pred)
                        data=make_features(detector,weights,frame,items,t,past)
                        candidate_scores,branch_scores=raw_scores(net,data)
                        decision,selected=frozen_decision(net,data)
                        selected_ids=[z["id"] for z in selected]
                        matched=[]
                        for tr in tracks:
                            if not tr["alive"]:continue
                            ranked=sorted(((overlap(tr["box"],z["box"]),z["id"]) for z in items),reverse=True)
                            best=ranked[0] if ranked else (0.,"")
                            matched.append(f"{tr['id']}->{best[1] if best[0]>=.05 else '?'}:{best[0]:.3f}")
                        for z in selected:
                            if any(m.split("->")[1].split(":")[0]==z["id"] for m in matched):continue
                            b=z["box"];seed=tuple(round(v) for v in (b[0],b[1],b[2]-b[0],b[3]-b[1]))
                            tracker=cv2.TrackerMIL_create();tracker.init(frame,seed)
                            tracks.append({"id":f"{vid}_T{next_track:02d}","tracker":tracker,"box":b,"alive":True})
                            next_track+=1
                        online_ids=[m.split("->")[1].split(":")[0] for m in matched if "->?:" not in m]
                        online_ids += [z["id"] for z in selected if z["id"] not in online_ids]
                        pname=preview(video_dir,case,frame,items,set(selected_ids),tracks,decision,t)
                        row={"video_id":vid,"checkpoint_id":case,"time_s":f"{t:.3f}","frame_index":frame_i,"read_status":"ok","decision":decision,
                             "branch_scores_uncalibrated":json.dumps(dict(zip(checkpoint["branch_labels"],[round(v,5) for v in branch_scores]))),
                             "candidate_scores_uncalibrated":json.dumps({z["id"]:round(s,5) for z,s in zip(items,candidate_scores)}),
                             "recommended_candidate_ids":";".join(selected_ids),"online_recommended_candidate_ids":";".join(dict.fromkeys(online_ids)),
                             "active_track_ids":";".join(tr["id"] for tr in tracks if tr["alive"]),
                             "active_track_boxes_xyxy":json.dumps({tr["id"]:[round(v,1) for v in tr["box"]] for tr in tracks if tr["alive"]}),
                             "history_matches":";".join(matched),"tracking_lost_ids":";".join(lost),"candidate_count":len(items),
                             "candidates_json":json.dumps([{"id":z["id"],"box":[round(v,1) for v in z["box"]],"detector_score":round(z["score"],5)} for z in items]),"preview_file":f"previews/{vid}/{pname}","error":""}
                        writer.writerow(row);file.flush();os.fsync(file.fileno())
                        log(f"CHECKPOINT {case} decision={decision} selected={selected_ids} online={list(dict.fromkeys(online_ids))} candidates={len(items)} lost={lost}")
                        past.extend((t,z["box"]) for z in items)
                    except Exception as exc:
                        row=dict.fromkeys(FIELDS,"")
                        row.update(video_id=vid,checkpoint_id=case,time_s=f"{t:.3f}",frame_index=frame_i,read_status="ok",decision="uncertain",error=f"{type(exc).__name__}: {exc}")
                        writer.writerow(row);file.flush();os.fsync(file.fileno())
                        log(f"INFERENCE_ERROR {case} {type(exc).__name__}: {exc}")
            finally:
                cap.release()
    log("END first blind pass; raw CSV closed")


if __name__ == "__main__":
    main()
