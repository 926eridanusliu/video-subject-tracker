"""Train a small saliency candidate ranker on frozen Faster R-CNN ROI features.

DAVSOD object/instance masks provide *saliency* supervision, not the final
editorial decision to attach text. Ground truth is used only to create labels
and evaluate results. At prediction time the inputs are the video frame and
the detector's boxes, never the DAVSOD mask or detector class names.

    .venv/bin/python day8_pretrained_ranker.py extract --data work/day8_davsod/data
    .venv/bin/python day8_pretrained_ranker.py train
    .venv/bin/python day8_pretrained_ranker.py demo
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)

from src.recommendation.visual_features import encode_frame

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "work/day8_davsod/data"
DEFAULT_OUT = ROOT / "work/day8_davsod/pretrained_ranker"


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1)*max(0, y2-y1)
    area_a = max(0, a[2]-a[0])*max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0])*max(0, b[3]-b[1])
    return inter/(area_a+area_b-inter) if area_a+area_b-inter else 0.0


def gt_boxes(instance_file):
    # Palette values encode instance IDs; converting to RGB would merge IDs.
    with Image.open(instance_file) as im:
        ids = np.asarray(im)
        if ids.ndim != 2:
            raise ValueError(f"Expected single-channel instance IDs: {instance_file}")
    boxes = []
    for k in np.unique(ids):
        if k == 0:
            continue
        ys, xs = np.nonzero(ids == k)
        if len(xs):
            boxes.append([float(xs.min()), float(ys.min()), float(xs.max()+1), float(ys.max()+1)])
    return boxes


def split_sequences(names):
    names = sorted(names)
    random.Random(19).shuffle(names)
    test = set(names[:max(2, round(.15*len(names)))])
    tune = set(names[len(test):len(test)+max(2, round(.15*len(names)))])
    split = {n: "test" if n in test else "tune" if n in tune else "train" for n in names}
    return split


def candidate_geometry(box, all_boxes, score, w, h):
    x1, y1, x2, y2 = box
    area = max(0, x2-x1)*max(0, y2-y1)
    max_area = max(max(0,b[2]-b[0])*max(0,b[3]-b[1]) for b in all_boxes)
    center = 1 - min(1., (((x1+x2)/(2*w)-.5)**2 + ((y1+y2)/(2*h)-.5)**2)**.5/.7071)
    return [area/(w*h), area/max_area if max_area else 0., center,
            (x1+x2)/(2*w), (y1+y2)/(2*h), score]


def extract(args):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights).eval().cpu()
    model.requires_grad_(False)
    names = sorted(p.name for p in args.data.iterdir() if (p/"Imgs").is_dir())
    split = split_sequences(names)
    args.out.mkdir(parents=True, exist_ok=True)
    records, frame_rows = [], []
    with torch.inference_mode():
        for seq in names:
            paths = sorted((args.data/seq/"Imgs").glob("*.png"))[::args.stride]
            for path in paths:
                gt = args.data/seq/"GT_instance_level"/path.name
                if not gt.exists():
                    raise FileNotFoundError(f"Instance masks missing: {gt}")
                target_boxes = gt_boxes(gt)
                with Image.open(path) as im:
                    image = im.convert("RGB")
                w, h = image.size
                tensor = weights.transforms()(image)
                pred = model([tensor])[0]
                proposed = [(box.tolist(), float(score)) for box, score in
                            zip(pred["boxes"], pred["scores"]) if score >= args.score]
                proposed = proposed[:args.top_k]
                frame_id = f"{seq}/{path.stem}"
                frame_rows.append({"frame": frame_id, "split": split[seq],
                                   "gt_objects": len(target_boxes), "candidates": len(proposed),
                                   "matched": 0})
                if not proposed:
                    continue
                box_rows = [{"x1":b[0],"y1":b[1],"x2":b[2],"y2":b[3]} for b,_ in proposed]
                visual = encode_frame(model, weights, image, box_rows)
                boxes = [p[0] for p in proposed]
                for j,(box,score) in enumerate(proposed):
                    match = max((iou(box, target) for target in target_boxes), default=0.)
                    # Discard the ambiguous middle; the mask never becomes an input feature.
                    label = 1 if match >= .5 else 0 if match < .2 else -1
                    records.append({"frame": frame_id, "split": split[seq],
                                    "box": box, "score": score, "match_iou": match,
                                    "label": label, "crop": visual[2*j],
                                    "context": visual[2*j+1], "scene": visual[-1].clone(),
                                    "geom": candidate_geometry(box, boxes, score, w, h)})
                frame_rows[-1]["matched"] = int(any(r["label"] == 1 for r in
                                                     records[-len(proposed):]))
            print(f"{seq}: {len(paths)} frames, {split[seq]}", flush=True)
    torch.save({"records": records, "frames": frame_rows, "splits": split,
                "encoder": "frozen Faster R-CNN MobileNetV3 FPN ROI box_head",
                "stride": args.stride, "score": args.score, "top_k": args.top_k},
               args.out/"candidate_features.pt")
    summary = {s: {"frames":sum(f["split"]==s for f in frame_rows),
                   "gt_frames":sum(f["split"]==s and f["gt_objects"]>0 for f in frame_rows),
                   "positive_frames":sum(f["split"]==s and f["matched"] for f in frame_rows),
                   "candidates":sum(r["split"]==s for r in records),
                   "positive_candidates":sum(r["split"]==s and r["label"]==1 for r in records)}
               for s in ("train","tune","test")}
    (args.out/"extract_summary.json").write_text(json.dumps({"splits":split,"counts":summary},indent=2))
    print(json.dumps(summary, indent=2), flush=True)


class Ranker(nn.Module):
    def __init__(self, visual=True):
        super().__init__()
        self.visual = visual
        if visual:
            self.crop = nn.Linear(1024, 16, bias=False)
            self.context = nn.Linear(1024, 16, bias=False)
            self.scene = nn.Linear(1024, 16, bias=False)
            self.head = nn.Sequential(nn.Linear(16*4+6, 24), nn.ReLU(), nn.Linear(24, 1))
        else:
            self.head = nn.Linear(6, 1)

    def forward(self, crop, context, scene, geom):
        if self.visual:
            a, b, c = self.crop(crop), self.context(context), self.scene(scene)
            features = torch.cat((a, b, a*c, torch.abs(a-b), geom), dim=-1)
        else:
            features = geom
        return self.head(features).squeeze(-1)


def tensors(records):
    return (torch.stack([r[k] for r in records]) for k in ("crop","context","scene"))


def evaluate(model, records, frames):
    grouped = defaultdict(list)
    with torch.inference_mode():
        crop, context, scene = tuple(tensors(records))
        geom = torch.tensor([r["geom"] for r in records],dtype=torch.float32)
        scores = model(crop, context, scene, geom).sigmoid().tolist()
    for r, score in zip(records, scores):
        grouped[r["frame"]].append((score,r))
    evaluable = [f for f in frames if f["gt_objects"]>0 and f["matched"]]
    top1 = 0
    by_sequence = defaultdict(lambda: [0, 0])
    for f in evaluable:
        selected = max(grouped[f["frame"]], key=lambda z:z[0])[1]
        top1 += selected["label"] == 1
        seq = f["frame"].split("/")[0]
        by_sequence[seq][0] += int(selected["label"] == 1)
        by_sequence[seq][1] += 1
    return {"frames_with_gt":sum(f["gt_objects"]>0 for f in frames),
            "frames_with_positive_detector_candidate":len(evaluable),
            "top1_correct":top1,
            "top1_accuracy_conditional":round(top1/len(evaluable),4) if evaluable else None,
            "per_sequence_correct_and_evaluable":dict(by_sequence)}


def confidence_baseline(records, frames):
    grouped = defaultdict(list)
    for r in records:
        grouped[r["frame"]].append(r)
    selected = [max(grouped[f["frame"]],key=lambda r:r["score"])
                for f in frames if f["matched"] and grouped[f["frame"]]]
    return {"top1_correct":sum(r["label"]==1 for r in selected),
            "evaluable":len(selected),
            "top1_accuracy_conditional":round(sum(r["label"]==1 for r in selected)/len(selected),4)
            if selected else None}


def fit(records, frames, visual, out, epochs=100):
    train = [r for r in records if r["split"]=="train" and r["label"]!=-1]
    tune = [r for r in records if r["split"]=="tune" and r["label"]!=-1]
    test = [r for r in records if r["split"]=="test" and r["label"]!=-1]
    def xy(rows):
        a,b,c=tuple(tensors(rows))
        return (a,b,c,torch.tensor([r["geom"] for r in rows],dtype=torch.float32),
                torch.tensor([r["label"] for r in rows],dtype=torch.float32))
    tr,tu,te=xy(train),xy(tune),xy(test)
    torch.manual_seed(7)
    model=Ranker(visual)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.05)
    best=(float("inf"),None,0)
    for epoch in range(1,epochs+1):
        model.train()
        # Full-batch optimization is sufficient for this small teaching sample.
        opt.zero_grad()
        logits=model(*tr[:-1])
        weights=torch.where(tr[-1]>0,2.,1.)
        loss=F.binary_cross_entropy_with_logits(logits,tr[-1],weight=weights)
        loss.backward();opt.step()
        model.eval()
        with torch.inference_mode():
            tune_loss=F.binary_cross_entropy_with_logits(model(*tu[:-1]),tu[-1]).item()
        if tune_loss<best[0]:
            best=(tune_loss,{k:v.detach().clone() for k,v in model.state_dict().items()},epoch)
    model.load_state_dict(best[1]);model.eval()
    # Score ALL proposals at evaluation, including ambiguous-IoU proposals.
    # They may appear at inference and should not silently disappear.
    subsets={s:([r for r in records if r["split"]==s],
                [f for f in frames if f["split"]==s]) for s in ("train","tune","test")}
    metrics={s:evaluate(model,*subsets[s]) for s in subsets}
    metrics["best_epoch_by_tune_bce"]=best[2]
    metrics["tune_bce"]=round(best[0],4)
    torch.save({"state_dict":model.state_dict(),"visual":visual},out)
    return metrics


def train(args):
    data=torch.load(args.out/"candidate_features.pt",map_location="cpu",weights_only=False)
    records, frames=data["records"],data["frames"]
    if not records or not all(any(r["split"]==s and r["label"]!=-1 for r in records)
                              for s in ("train","tune","test")):
        raise ValueError("Need labeled candidates in train, tune, and test splits")
    results={"visual":fit(records,frames,True,args.out/"visual_ranker.pt",args.epochs),
             "geometry_only":fit(records,frames,False,args.out/"geometry_ranker.pt",args.epochs),
             "detector_confidence":{s:confidence_baseline(
                 [r for r in records if r["split"]==s],
                 [f for f in frames if f["split"]==s]) for s in ("train","tune","test")},
             "split_sequences":data["splits"],
             "note":"GT creates saliency labels only; no motion or editorial preference yet. "
                    "Top-1 accuracy is conditional on a positive detector candidate."}
    (args.out/"evaluation.json").write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))


def demo(args):
    """Score day-6 user examples without using their class labels as inputs."""
    import cv2
    source=ROOT/"work/day6_features"
    saved=torch.load(source/"frozen_roi_features.pt",map_location="cpu",weights_only=False)
    by_id={tuple(r["identity"]):r for r in saved["records"]}
    with (source/"feature_index.csv").open(newline="") as h:
        rows=list(csv.DictReader(h))
    with (ROOT/"work/day5_online/sampled_detections.csv").open(newline="") as h:
        paths={(r["video_id"],r["time_s"]):r["video_file"] for r in csv.DictReader(h)}
    model=Ranker(True)
    model.load_state_dict(torch.load(args.out/"visual_ranker.pt",map_location="cpu",
                                     weights_only=False)["state_dict"])
    model.eval()
    groups=defaultdict(list)
    for row in rows:
        groups[(row["video_id"],row["time_s"])].append(row)
    for frame, group in groups.items():
        cap=cv2.VideoCapture(paths[frame]);w=cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        h=cap.get(cv2.CAP_PROP_FRAME_HEIGHT);cap.release()
        boxes=[[float(v) for v in row["original_box"].split()] for row in group]
        ranking=[]
        for row,box in zip(group,boxes):
            feature=by_id[(*frame,row["candidate_in_frame"])]
            geom=torch.tensor([candidate_geometry(box,boxes,float(row["detector_score"]),w,h)])
            with torch.inference_mode():
                score=model(feature["crop"][None],feature["context"][None],
                            feature["scene"][None],geom).sigmoid().item()
            ranking.append((score,row["candidate_in_frame"],row["human_note"]))
        print(f"video {frame[0]}, {frame[1]}s:",
              [(number,note,round(score,3)) for score,number,note in
               sorted(ranking,reverse=True)])
    print("Scores are uncalibrated saliency outputs, not editorial recommendation probabilities.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    ex=sub.add_parser("extract")
    ex.add_argument("--data",type=Path,default=DEFAULT_DATA)
    ex.add_argument("--out",type=Path,default=DEFAULT_OUT)
    ex.add_argument("--stride",type=int,default=10)
    ex.add_argument("--score",type=float,default=.3)
    ex.add_argument("--top-k",type=int,default=8)
    tr=sub.add_parser("train")
    tr.add_argument("--out",type=Path,default=DEFAULT_OUT)
    tr.add_argument("--epochs",type=int,default=100)
    de=sub.add_parser("demo")
    de.add_argument("--out",type=Path,default=DEFAULT_OUT)
    args=p.parse_args()
    if args.command=="extract":extract(args)
    elif args.command=="train":train(args)
    else:demo(args)


if __name__=="__main__":main()
