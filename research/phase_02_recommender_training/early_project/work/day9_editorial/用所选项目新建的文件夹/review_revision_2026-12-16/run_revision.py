"""Post-review causal replay; preserves the blind run and original weights.

MIL initialization errors are isolated per proposed track. An existing track
may keep a recommendation when the current model branch says uncertain, if a
current proposal still overlaps the tracked box. All inputs are past/current.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import argparse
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

SCHEDULE = json.loads((HERE.parent / "first_blind_run_2026-12-14" / "frozen_versions_and_schedule.json").read_text())
FIELDS = ["video_id", "checkpoint_id", "time_s", "frame_index", "read_status", "decision",
          "branch_scores_uncalibrated", "candidate_scores_uncalibrated", "recommended_candidate_ids",
          "online_recommended_candidate_ids", "active_track_ids", "active_track_boxes_xyxy",
          "history_matches", "tracking_lost_ids", "candidate_count", "candidates_json", "preview_file", "error",
          "online_decision", "tracker_init_errors", "source_frame_near_black"]


def log(message):
    with (HERE / "run_v4.log").open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now(timezone.utc).isoformat()} {message}\n")
        f.flush()
    print(message, flush=True)


def resized(bgr):
    h, w = bgr.shape[:2]
    scale = min(1., 960 / max(h, w))
    return cv2.resize(bgr, (round(w * scale), round(h * scale))) if scale < 1 else bgr


def color_component_candidate(pred, frame):
    """Conservative object proposal from an uncovered saturated purple region.

    This is an experimental proposal generator, never an editorial label. It
    has no video ID, reviewed box, or future frame as input. It is evaluated
    on the development videos only and must not be treated as validated recall.
    """
    import numpy as np
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (115, 35, 20), (175, 255, 225))
    anchor = None
    anchor_score = None
    for box, score in zip(pred["boxes"], pred["scores"]):
        if float(score) < .05: break
        b = [int(v) for v in box.tolist()]
        x1,y1,x2,y2 = (max(0,b[0]),max(0,b[1]),min(width,b[2]),min(height,b[3]))
        area = max(0,x2-x1)*max(0,y2-y1)
        if not (.02 <= area/(width*height) <= .22): continue
        if area and float((mask[y1:y2,x1:x2]>0).mean()) >= .6:
            anchor = (x1,y1,x2,y2)
            anchor_score = float(score)
            break
    if anchor is None: return []
    x1,y1,x2,y2=anchor
    pad=5
    mask[max(0,y1-pad):min(height,y2+pad),max(0,x1-pad):min(width,x2+pad)]=0
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    _,_,stats,_=cv2.connectedComponentsWithStats(mask)
    components=sorted((s for s in stats[1:] if s[4] >= .015*width*height),key=lambda s:-s[4])
    rescued = {"id":"", "box":list(map(float,anchor)), "score":anchor_score,
               "source":"rescued_detector"}
    if not components:return [rescued]
    xx,yy,ww,hh,_=components[0]
    if ww < .06*width or hh < .08*height:return [rescued]
    # The color component covers fruit bodies; include room above for a stem.
    box=[float(max(0,xx-5)),float(max(0,yy-round(.055*height))),
         float(min(width,xx+ww+5)),float(min(height,yy+hh+5))]
    return [rescued,{"id":"", "box":box, "score":.25, "source":"color_component"}]


def detector_candidates(pred, frame):
    items = []
    height, width = frame.shape[:2]
    for box, score in zip(pred["boxes"], pred["scores"]):
        if float(score) < .25 or len(items) >= 8:
            break
        b = [float(v) for v in box.tolist()]
        # A proposal covering virtually the entire image cannot localize one
        # subject. Keep this as a detector rejection, not a negative label.
        area = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
        if area / (width * height) > .6:
            continue
        if any(overlap(b, prior["box"]) >= .8 for prior in items):
            continue
        items.append({"id": str(len(items) + 1), "box": b, "score": float(score),"source":"fasterrcnn"})
    for extra in color_component_candidate(pred,frame):
        if len(items)>=8:break
        if any(overlap(extra["box"],z["box"])>.5 for z in items):continue
        extra["id"]=str(len(items)+1)
        items.append(extra)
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
    cv2.putText(canvas,f"{time_s:.2f}s {decision} green=online blue=track",(8,29),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
    name=f"{checkpoint_id}.jpg"
    cv2.imwrite(str(video_dir/name),canvas)
    return name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-id", action="append", help="Run only selected video ID(s)")
    parser.add_argument("--source", action="append", help="Override path as VIDEO_ID=MP4_PATH")
    args = parser.parse_args()
    overrides = dict(entry.split("=", 1) for entry in (args.source or []))
    raw = HERE / "revised_predictions_v4.csv"
    if raw.exists():
        raise SystemExit("Refusing to overwrite revised predictions")
    torch.set_num_threads(4)
    checkpoint=torch.load(ROOT/"work/day9_editorial/editorial_v1.pt",map_location="cpu",weights_only=False)
    net=EditorialNet().eval();net.load_state_dict(checkpoint["state_dict"])
    weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    detector=fasterrcnn_mobilenet_v3_large_fpn(weights=weights).eval().cpu()
    detector.requires_grad_(False)
    log("START post-review replay: frozen weights and fixed checkpoints")
    with raw.open("x",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,fieldnames=FIELDS);writer.writeheader();file.flush();os.fsync(file.fileno())
        for video in SCHEDULE["videos"]:
            vid=video["video_id"]
            if args.video_id and vid not in args.video_id: continue
            path=Path(overrides.get(vid,video["path"]))
            if not path.is_file():
                log(f"SOURCE_MISSING {vid} {path}")
                continue
            video_dir=HERE/"previews_v4"/vid;video_dir.mkdir(parents=True,exist_ok=True)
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
                    near_black = float((frame.max(axis=2) < 8).mean()) > .99
                    lost=[]
                    if near_black:
                        for tr in tracks:
                            if tr["alive"]: tr["alive"]=False; lost.append(tr["id"])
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
                        items=detector_candidates(pred,frame)
                        data=make_features(detector,weights,frame,items,t,past)
                        candidate_scores,branch_scores=raw_scores(net,data)
                        decision,selected=frozen_decision(net,data)
                        selected_ids=[z["id"] for z in selected]
                        # Greedy one-to-one association avoids assigning one proposal
                        # to two active tracks while allowing separate nearby sheep.
                        pairs=sorted(((overlap(tr["box"],z["box"]),tr["id"],z["id"])
                                      for tr in tracks if tr["alive"] for z in items),reverse=True)
                        assignments={}; used_candidates=set()
                        for iou,tid,cid in pairs:
                            if iou < .05: break
                            if tid not in assignments and cid not in used_candidates:
                                assignments[tid]=(cid,iou);used_candidates.add(cid)
                        matched=[f"{tr['id']}->{assignments[tr['id']][0]}:{assignments[tr['id']][1]:.3f}"
                                 if tr["id"] in assignments else f"{tr['id']}->?:0.000"
                                 for tr in tracks if tr["alive"]]
                        tracker_errors=[]
                        for z in selected:
                            if z["id"] in used_candidates:continue
                            if len([tr for tr in tracks if tr["alive"]])>=5:break
                            b=z["box"];seed=tuple(round(v) for v in (b[0],b[1],b[2]-b[0],b[3]-b[1]))
                            try:
                                if seed[2]<=0 or seed[3]<=0: raise ValueError(f"invalid seed {seed}")
                                tracker=cv2.TrackerMIL_create();tracker.init(frame,seed)
                                tracks.append({"id":f"{vid}_T{next_track:02d}","tracker":tracker,"box":b,"alive":True})
                                next_track+=1
                            except Exception as exc:
                                tracker_errors.append(f"#{z['id']} {type(exc).__name__}: {exc}")
                        online_ids=[assignments[tr["id"]][0] for tr in tracks if tr["alive"] and tr["id"] in assignments]
                        online_ids += [z["id"] for z in selected if z["id"] not in online_ids and
                                       any(tr["alive"] and overlap(tr["box"],z["box"])>.99 for tr in tracks)]
                        online_ids=list(dict.fromkeys(online_ids))[:5]
                        online_decision="recommend" if online_ids else decision
                        pname=preview(video_dir,case,frame,items,set(online_ids),tracks,online_decision,t)
                        row={"video_id":vid,"checkpoint_id":case,"time_s":f"{t:.3f}","frame_index":frame_i,"read_status":"ok","decision":decision,
                             "branch_scores_uncalibrated":json.dumps(dict(zip(checkpoint["branch_labels"],[round(v,5) for v in branch_scores]))),
                             "candidate_scores_uncalibrated":json.dumps({z["id"]:round(s,5) for z,s in zip(items,candidate_scores)}),
                             "recommended_candidate_ids":";".join(selected_ids),"online_recommended_candidate_ids":";".join(dict.fromkeys(online_ids)),
                             "active_track_ids":";".join(tr["id"] for tr in tracks if tr["alive"]),
                             "active_track_boxes_xyxy":json.dumps({tr["id"]:[round(v,1) for v in tr["box"]] for tr in tracks if tr["alive"]}),
                             "history_matches":";".join(matched),"tracking_lost_ids":";".join(lost),"candidate_count":len(items),
                             "candidates_json":json.dumps([{"id":z["id"],"box":[round(v,1) for v in z["box"]],"proposal_score":round(z["score"],5),"source":z["source"]} for z in items]),"preview_file":f"previews_v4/{vid}/{pname}","error":""}
                        row.update(online_decision=online_decision, tracker_init_errors=" | ".join(tracker_errors),
                                   source_frame_near_black=near_black)
                        writer.writerow(row);file.flush();os.fsync(file.fileno())
                        log(f"CHECKPOINT {case} decision={decision} online_decision={online_decision} selected={selected_ids} online={online_ids} candidates={len(items)} lost={lost} tracker_errors={tracker_errors}")
                        past.extend((t,z["box"]) for z in items)
                    except Exception as exc:
                        row=dict.fromkeys(FIELDS,"")
                        row.update(video_id=vid,checkpoint_id=case,time_s=f"{t:.3f}",frame_index=frame_i,read_status="ok",decision="uncertain",error=f"{type(exc).__name__}: {exc}")
                        writer.writerow(row);file.flush();os.fsync(file.fileno())
                        log(f"INFERENCE_ERROR {case} {type(exc).__name__}: {exc}")
            finally:
                cap.release()
    log("END post-review replay; revised CSV closed")


if __name__ == "__main__":
    main()
