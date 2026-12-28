"""Auditable first editorial recommender on frozen Faster R-CNN ROI vectors.

Run: .venv/bin/python day9_editorial_train.py audit|train
All labels are human-reviewed; unselected proposals are not assigned negatives.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_FPN_Weights, fasterrcnn_mobilenet_v3_large_fpn

from src.recommendation.visual_features import encode_frame
from src.recommendation.ranker import Ranker, candidate_geometry

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "work"
OUT = WORK / "day9_editorial"
OLD = WORK / "day8_teacher_review_candidates.csv"
NEW = WORK / "work/day9_model_v2/reviewed_labels.csv"
NEG = WORK / "day9_editorial/reviewed_candidate_negatives.csv"
OLD_DET = WORK / "day5_online/sampled_detections.csv"
OTHER_DET = WORK / "day5_candidates/sampled_detections.csv"
NEW_DET = WORK / "work/day9_private/detections.csv"
FIELDS = ["video_id","case_id","observed_until_s","candidate_id","label","label_source","review_status","train_eligible","exclude_reason","split_group"]
VIDEO = {"coffee":"coffee","falling_cup":"falling_cup","animal":"cat","moon":"moon","scene6":"clouds","small_animal":"small_animal","street":"street","close_birds":"close_birds","scene5":"distant_birds"}
CASE_FILE = {"coffee":"A_cup_of_Kenyan_Coffee.webm","falling_cup":"Slow_motion_video_of_cup_falling_on_floor.webm","animal":"Cat_Plays.webm","moon":"IMG_2309.MOV","scene6":"Clouds_Time_Lapse.webm","small_animal":"IMG_3668.MOV","street":"People_waiting_to_cross_the_street.webm","close_birds":"EE05986E-C73A-4FEC-857A-D78A5E6063BF.MOV","scene5":"Flying_Birds.webm"}
NEW_FILE = {"4439948":"4439948-hd_1080_1920_30fps.mp4","5703372":"5703372-uhd_2160_3744_30fps.mp4","6945213":"6945213-hd_1080_1920_30fps.mp4","7703997":"7703997-hd_1080_1920_25fps.mp4"}
OLD_ID = {"coffee":"1","falling_cup":"2","animal":"3","street":"4","scene5":"5","scene6":"6"}
EXTRA_ID = {"close_birds":"2","small_animal":"3","moon":"4"}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def case_parts(case):
    return case.rsplit("_",1)[0], int(case.rsplit("_",1)[1][:-1])


def inventory():
    old_det = read_csv(OLD_DET); extra_det = read_csv(OTHER_DET); new_det = read_csv(NEW_DET)
    by_old = defaultdict(list); by_extra = defaultdict(list); by_new = defaultdict(list)
    for r in old_det: by_old[(r["video_id"],int(r["time_s"]))].append(r)
    for r in extra_det: by_extra[(r["video_id"],int(r["time_s"]))].append(r)
    for r in new_det: by_new[r["case_id"]].append(r)
    return by_old,by_extra,by_new


def audit():
    OUT.mkdir(parents=True,exist_ok=True)
    old = read_csv(OLD); new = read_csv(NEW); negatives = read_csv(NEG)
    by_old,by_extra,by_new = inventory()
    labels=defaultdict(list)
    for r in old: labels[r["case_id"]].append(r)
    for r in new: labels[r["case_id"]].append(r)
    for r in negatives:
        if not any(x.get("candidate_id")==r["candidate_id"] for x in labels[r["case_id"]]):
            labels[r["case_id"]].append(r)
        else:
            raise ValueError(f"Conflicting review for {r['case_id']} #{r['candidate_id']}")
    rows=[]; conflicts=[]
    for case, reviewed in sorted(labels.items()):
        if case[0].isdigit():
            video_id=case.split("_")[0]; t=int(reviewed[0]["observed_until_s"])
            ids=[str(x["candidate_id"]) for x in by_new[case]]
        else:
            prefix,t=case_parts(case); video_id=VIDEO[prefix]
            source=by_extra if prefix in EXTRA_ID else by_old
            source_id=EXTRA_ID.get(prefix,OLD_ID.get(prefix))
            ids=[x["candidate_in_frame"] for x in source[(source_id,t)]]
            if prefix=="coffee": ids=[i for i in ids if int(i)<=4]
            if prefix=="falling_cup": ids=[i for i in ids if int(i)<=6]
            if prefix in ("animal","moon","small_animal"): ids=["1"]
            if prefix in ("scene5","scene6"): ids=[]
        if len(ids)!=len(set(ids)): conflicts.append(f"duplicate proposal ID {case}")
        reviewed_by_id={str(r["candidate_id"]):r for r in reviewed if r.get("candidate_id")}
        case_label=next((r for r in reviewed if not r.get("candidate_id")),None)
        for cid in ids:
            r=reviewed_by_id.get(cid)
            if r:
                label=r.get("reviewed_label",r.get("decision",""))
                src=r.get("label_source",""); eligible=r.get("train_eligible","yes")
                if label=="invalid_candidate": eligible="no"
                reason=r.get("reason","") if eligible!="yes" else ""
                status=r.get("review_status","approved")
            else:
                label="unreviewed";src="no_individual_review";eligible="no";reason="candidate not individually reviewed";status="unreviewed"
            rows.append(dict(zip(FIELDS,[video_id,case,t,cid,label,src,status,eligible,reason,video_id])))
        for cid,r in reviewed_by_id.items():
            if cid not in ids and r.get("reviewed_label") not in ("unresolved",): conflicts.append(f"reviewed candidate missing: {case} #{cid}")
        if case_label:
            label=case_label.get("reviewed_label",case_label.get("decision",""))
            if label=="unresolved":label="out_of_scope"
            eligible="yes" if label in ("none","invalid_candidate","out_of_scope") else "no"
            reason="case branch only; excluded from candidate ranking" if label=="out_of_scope" else ("" if eligible=="yes" else case_label.get("reason",""))
            rows.append(dict(zip(FIELDS,[video_id,case,t,"",label,case_label.get("label_source",""),case_label.get("review_status","approved"),eligible,reason,video_id])))
        elif any(r.get("reviewed_label")=="invalid_candidate" for r in reviewed):
            rows.append(dict(zip(FIELDS,[video_id,case,t,"","invalid_candidate","user_confirmed","approved","yes","case branch only; candidate box unusable",video_id])))
    write_csv(OUT/"training_manifest.csv",rows,FIELDS)
    summary={"videos_total":len(set(r["video_id"] for r in rows)),
             "videos_with_training_labels":len(set(r["video_id"] for r in rows if r["train_eligible"]=="yes")),
             "case_count":len(set(r["case_id"] for r in rows)),
             "label_rows":dict(Counter(r["label"] for r in rows)),
             "trainable_label_rows":dict(Counter(r["label"] for r in rows if r["train_eligible"]=="yes")),
             "conflicts":conflicts,
             "split_policy":"one complete video per group; all available reviewed videos used for prototype fitting; no validation metric"}
    (OUT/"audit_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    if conflicts: raise ValueError("Audit conflicts found")
    return rows


def frame_image(path,t,resize=False):
    cap=cv2.VideoCapture(str(path)); fps=cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES,round(t*fps)); ok,bgr=cap.read();cap.release()
    if not ok: raise RuntimeError(f"Cannot read {path} at {t}s")
    h,w=bgr.shape[:2];scale=min(1.,960/max(h,w))
    if resize and scale<1: bgr=cv2.resize(bgr,(round(w*scale),round(h*scale)))
    return Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))


def source_candidates(case,t):
    by_old,by_extra,by_new=inventory()
    if case[0].isdigit():
        vid=case.split("_")[0];path=WORK/NEW_FILE[vid]
        rr=by_new[case]
        return path,[{"id":str(r["candidate_id"]),"box":list(map(float,r["box_xyxy"].split())),"score":float(r["detector_score"])} for r in rr]
    prefix,_=case_parts(case);path=WORK/CASE_FILE[prefix]
    source=by_extra if prefix in EXTRA_ID else by_old
    rr=source[(EXTRA_ID.get(prefix,OLD_ID.get(prefix)),t)]
    if prefix=="coffee":rr=[r for r in rr if int(r["candidate_in_frame"])<=4]
    if prefix=="falling_cup":rr=[r for r in rr if int(r["candidate_in_frame"])<=6]
    if prefix in ("animal","moon","small_animal"):rr=[r for r in rr if r["candidate_in_frame"]=="1"]
    if prefix in ("scene5","scene6"):rr=[]
    return path,[{"id":r["candidate_in_frame"],"box":[float(r[k]) for k in ("x1","y1","x2","y2")],"score":float(r["score"])} for r in rr]


def history(case,t,box,current_area,w,h):
    """Only previous detector proposals, selected without class or truth IDs."""
    vid=case.split("_")[0] if case[0].isdigit() else case_parts(case)[0]
    past=[]
    if case[0].isdigit():
        for prior in (1,2,4,8,22):
            if prior>=t:continue
            prev_case=f"{vid}_{prior}s"
            if prev_case in {r["case_id"] for r in read_csv(NEW_DET)}:
                _,items=source_candidates(prev_case,prior)
                past.extend((prior,z["box"]) for z in items)
    else:
        prefix=vid;key=EXTRA_ID.get(prefix,OLD_ID.get(prefix))
        src=read_csv(OTHER_DET if prefix in EXTRA_ID else OLD_DET)
        for r in src:
            if r["video_id"]==key and float(r["time_s"])<t:
                past.append((float(r["time_s"]),[float(r[k]) for k in ("x1","y1","x2","y2")]))
    cx=(box[0]+box[2])/2/w;cy=(box[1]+box[3])/2/h
    matched=[]
    for pt,b in past:
        pcx=(b[0]+b[2])/2/w;pcy=(b[1]+b[3])/2/h
        dist=((cx-pcx)**2+(cy-pcy)**2)**.5
        if dist<.12:matched.append((pt,max(0,b[2]-b[0])*max(0,b[3]-b[1])/(w*h)))
    if not matched:return [0.,0.,current_area,0.]
    return [min(1.,(t-min(x[0] for x in matched))/20),min(1.,len(set(x[0] for x in matched))/5),max([current_area]+[x[1] for x in matched]),1.]


def box_iou(a,b):
    x1=max(a[0],b[0]);y1=max(a[1],b[1]);x2=min(a[2],b[2]);y2=min(a[3],b[3])
    inter=max(0.,x2-x1)*max(0.,y2-y1)
    aa=max(0.,a[2]-a[0])*max(0.,a[3]-a[1]);bb=max(0.,b[2]-b[0])*max(0.,b[3]-b[1])
    return inter/(aa+bb-inter) if aa+bb>inter else 0.


def dedupe_selected(items,probabilities,threshold=.5):
    """Keep the highest-confidence detector box in each IoU >= 0.8 cluster."""
    selected=[i for i,p in enumerate(probabilities) if float(p)>=threshold]
    selected.sort(key=lambda i:items[i]["score"],reverse=True)
    kept=[]
    for i in selected:
        if all(box_iou(items[i]["box"],items[j]["box"])<.8 for j in kept):kept.append(i)
    return [items[i] for i in kept]


class EditorialNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.crop=nn.Linear(1024,8);self.context=nn.Linear(1024,8);self.scene=nn.Linear(1024,8)
        self.candidate=nn.Sequential(nn.Linear(8*3+10,16),nn.ReLU(),nn.Linear(16,1))
        self.branch=nn.Sequential(nn.Linear(8+2,12),nn.ReLU(),nn.Linear(12,4))
    def forward(self,crop,context,scene,geom,has_candidates=True):
        a=F.relu(self.crop(crop));b=F.relu(self.context(context));c=F.relu(self.scene(scene))
        scores=self.candidate(torch.cat([a,b,c,geom],dim=-1)).squeeze(-1)
        summary=torch.stack([scores.sigmoid().max(),torch.tensor(float(scores.numel())/8)]) if has_candidates else torch.zeros(2)
        branch=self.branch(torch.cat([c[:1],summary.reshape(1,2)],dim=-1))
        return scores,branch.squeeze(0)


def train():
    manifest=audit(); by_case=defaultdict(list)
    for r in manifest:by_case[r["case_id"]].append(r)
    torch.manual_seed(19);np.random.seed(19);random.seed(19);torch.set_num_threads(4)
    weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    detector=fasterrcnn_mobilenet_v3_large_fpn(weights=weights).eval().cpu();detector.requires_grad_(False)
    sal=Ranker(True);sal.load_state_dict(torch.load(WORK/"day8_davsod/pretrained_ranker/visual_ranker.pt",map_location="cpu",weights_only=False)["state_dict"]);sal.eval()
    data=[]
    for case,review in sorted(by_case.items()):
        if not any(r["train_eligible"]=="yes" for r in review):continue
        t=int(review[0]["observed_until_s"]);path,items=source_candidates(case,t)
        im=frame_image(path,t,resize=case[0].isdigit());w,h=im.size
        crows=[dict(zip(("x1","y1","x2","y2"),z["box"])) for z in items]
        with torch.inference_mode(): raw_vec=encode_frame(detector,weights,im,crows)
        vec=raw_vec.clone()
        scene=vec[-1]
        feats=[];sal_scores=[]
        for i,z in enumerate(items):
            g=candidate_geometry(z["box"],[x["box"] for x in items],z["score"],w,h)
            hist=history(case,t,z["box"],g[0],w,h)
            feats.append((vec[2*i],vec[2*i+1],scene,torch.tensor(g+hist,dtype=torch.float32)))
            with torch.inference_mode():sal_scores.append(float(sal(vec[2*i][None],vec[2*i+1][None],scene[None],torch.tensor([g])).sigmoid()))
        labels={r["candidate_id"]:(1 if r["label"]=="recommend" else 0) for r in review if r["train_eligible"]=="yes" and r["label"] in ("recommend","do_not_recommend")}
        case_label="recommend" if any(r["label"]=="recommend" for r in review) else next((r["label"] for r in review if r["label"] in ("none","invalid_candidate","out_of_scope")),"unreviewed")
        data.append({"case":case,"video":review[0]["video_id"],"items":items,"features":feats,"scene":scene,"labels":labels,"case_label":case_label,"sal":sal_scores})
        print("features",case,len(items),case_label,flush=True)
    torch.save(data,OUT/"frozen_editorial_features.pt")
    net=EditorialNet();opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.03)
    history_rows=[]
    branch_weights=torch.tensor([1.,11/3,11.,11/5])
    for epoch in range(1,151):
        net.train();opt.zero_grad();losses=[]
        for d in data:
            fs=d["features"]
            if fs:
                crop=torch.stack([x[0] for x in fs]);context=torch.stack([x[1] for x in fs]);scene=torch.stack([x[2] for x in fs]);geom=torch.stack([x[3] for x in fs])
            else:
                crop=torch.empty((0,1024));context=torch.empty((0,1024));scene=d["scene"][None];geom=torch.empty((0,10))
            # Empty-candidate scene uses one dummy visual row only for branch.
            if not fs:
                crop=torch.zeros((1,1024));context=torch.zeros((1,1024));geom=torch.zeros((1,10))
            scores,branch=net(crop,context,scene,geom,has_candidates=bool(fs))
            for i,z in enumerate(d["items"]):
                if z["id"] in d["labels"]:
                    target=torch.tensor(float(d["labels"][z["id"]]));losses.append(F.binary_cross_entropy_with_logits(scores[i],target))
            if d["case_label"] in ("recommend","none","invalid_candidate","out_of_scope"):
                target=torch.tensor({"recommend":0,"none":1,"invalid_candidate":2,"out_of_scope":3}[d["case_label"]])
                losses.append(F.cross_entropy(branch[None],target[None],weight=branch_weights)*branch_weights[target])
        loss=torch.stack(losses).mean();loss.backward();opt.step()
        if epoch in (1,25,50,100,150):history_rows.append({"epoch":epoch,"training_loss":round(float(loss.detach()),6)})
    net.eval();torch.save({"state_dict":net.state_dict(),"seed":19,"epochs":150,"feature_dim":1034,"branch_labels":["recommend","none","invalid_candidate","out_of_scope"],"candidate_threshold":0.5},OUT/"editorial_v1.pt")
    write_csv(OUT/"training_history.csv",history_rows,["epoch","training_loss"])
    old_v2={r["case_id"]:r for r in read_csv(WORK/"work/day9_model_v2/case_results.csv")}
    pred=[]
    with torch.inference_mode():
        for d in data:
            fs=d["features"]
            if fs:
                crop=torch.stack([x[0] for x in fs]);context=torch.stack([x[1] for x in fs]);scene=torch.stack([x[2] for x in fs]);geom=torch.stack([x[3] for x in fs])
            else:
                crop=torch.zeros((1,1024));context=torch.zeros((1,1024));scene=d["scene"][None];geom=torch.zeros((1,10))
            scores,branch=net(crop,context,scene,geom,has_candidates=bool(fs));probs=branch.softmax(0);branch_name=["recommend","none","invalid_candidate","out_of_scope"][int(probs.argmax())]
            if float(probs.max())<.5:branch_name="uncertain"
            ps=scores.sigmoid().tolist()[:len(d["items"])]
            chosen=";".join(z["id"] for z in dedupe_selected(d["items"],ps)) if branch_name=="recommend" else ""
            if branch_name=="recommend" and not chosen:branch_name="uncertain"
            ranked=";".join(f"{z['id']}:{p:.3f}" for z,p in sorted(zip(d["items"],ps),key=lambda x:-x[1]))
            sal_rank=";".join(f"{z['id']}:{p:.3f}" for z,p in sorted(zip(d["items"],d["sal"]),key=lambda x:-x[1]))
            v2=old_v2.get(d["case"],{})
            pred.append({"video_id":d["video"],"case_id":d["case"],"reviewed_case_label":d["case_label"],"reviewed_positive_ids":";".join(d["labels"] and [k for k,v in d["labels"].items() if v==1] or []),"editorial_branch":branch_name,"editorial_ids":chosen,"branch_probs":";".join(f"{x:.3f}" for x in probs.tolist()),"editorial_ranking":ranked,"saliency_ranking":sal_rank,"day9_rule_status":v2.get("v2_status","unavailable"),"day9_rule_id":v2.get("v2_candidate_id",""),"note":"training fit; no independent accuracy"})
    write_csv(OUT/"case_predictions.csv",pred,list(pred[0]))
    print("saved",OUT,history_rows[-1],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("command",choices=["audit","train"]);a=p.parse_args()
    audit() if a.command=="audit" else train()
