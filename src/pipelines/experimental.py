"""Post-v38 reviewed whole-object candidate experiment; browser release remains v17.

Run with ``python recommend_video_v41_postblind_candidate.py VIDEO.mp4 --mask-model
MODEL.pth --face-model YUNET.onnx --output-dir OUTPUT``. The frozen v38 first-pass
outputs remain untouched.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import traceback
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
    maskrcnn_resnet50_fpn_v2,
)

HERE = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("EDITORIAL_WORK_ROOT", str(HERE / "data")))
ROOT = HERE
sys.path.insert(0, str(ROOT))
from src.pipelines.media import black_fraction
from src.recommendation.visual_features import encode_frame, detect_with_features
from src.recommendation.ranker import candidate_geometry
from src.recommendation.editorial_model import EditorialNet
from src.recommendation.online_decision import output as model_output, overlap

MODEL_SHA256 = "ced2c177abf8e3d1f7b6830689e299acfbbdc4052aba805510caf91f2287b83d"
FACE_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
BRANCH_LABELS = ["recommend", "none", "invalid_candidate", "out_of_scope"]
RULES = {
    "frame_max_side": 960,
    "detector_score_min": 0.25,
    "candidate_cap": 8,
    "duplicate_iou": 0.8,
    "frame_area_max": 0.6,
    "max_independent_recommendations": 5,
    "near_black_fraction_min": 0.99,
    "tracker": "OpenCV TrackerMIL",
    "purple_component_experimental": True,
    "online_match_iou_min": 0.10,
    "online_duplicate_iou": 0.55,
    "tracker_appearance_min": 0.55,
    "carry_appearance_min": 0.82,
    "carry_visible_conflict_iou": 0.15,
    "carry_max_missing_checkpoints": 1,
    "dormant_max_missing_checkpoints": 5,
    "tracker_max_center_shift_fraction": 0.18,
    "carry_max_center_shift_fraction": 0.05,
    "carry_visual_similarity_min": 0.50,
    "late_start_abstain_checkpoints": 2,
    "late_start_probe_growth_ratio": 1.50,
    "late_start_relative_peak_ratio": 0.25,
    "late_start_probe_match_iou": 0.10,
    "late_start_probe_center_shift_fraction": 0.08,
    "opencv_rng_seed": 19,
    "local_alternative_iou_min": 0.10,
    "local_alternative_score_gain_min": 0.05,
    "local_alternative_aspect_ratio_factor_min": 1.8,
    "rpn_sparse_rescue": True,
    "sparse_branch_override": True,
    "paired_part_whole_proposal": True,
    "fragmentary_start_guard": True,
    "track_identity_appearance_guard": True,
    "mature_track_size_collapse_guard": True,
    "portrait_interface_guard": True,
    "portrait_reviewed_content_guard": True,
    "same_class_object_peer_choice": True,
    "part_whole_animal_choice": True,
    "colored_whole_object_choice": True,
    "mask_instance_candidates": True,
    "mask_composite_suppression": True,
    "mask_simultaneous_start": True,
    "mask_person_fragment_guard": True,
    "mask_cat_identity_guard": True,
    "person_mask_full_box_relink": True,
    "mask_late_independent_start": True,
    "primary_composite_guard": True,
    "mask_peer_composite_guard": True,
    "sudden_size_collapse_hide": True,
    "same_class_crowd_mask_probe": True,
    "historical_same_class_mask_probe": True,
    "portrait_cat_group_low_editorial_guard": True,
    "portrait_social_candidate_probe": True,
    "portrait_cat_tile_min_score": .65,
    "portrait_cat_template_min_match": .68,
    "bottom_right_portrait_overlay_guard": True,
    "animal_only_startup_rescue": True,
    "crowded_animal_partial_start_hide": True,
    "tracker_update_stride_when_crowded": 5,
    "portrait_face_rescue": True,
    "portrait_face_min_score": .90,
    "portrait_face_max_bottom_fraction": .78,
}
TIMELINE_FIELDS = [
    "time_s", "frame_index", "read_status", "decision", "model_decision",
    "model_selected_candidate_ids", "online_recommended_candidate_ids",
    "online_track_ids", "active_track_ids", "candidate_count", "candidates_json",
    "tracks_json", "branch_scores_uncalibrated", "near_black_source_frame",
    "tracking_lost_ids_since_previous_checkpoint", "tracker_init_errors",
    "preview_file", "is_video_end", "error", "online_carry_track_ids",
    "hidden_track_ids", "retired_track_ids", "startup_mode",
    "startup_rejected_candidate_ids", "new_track_ids_at_checkpoint", "decision_reason",
    "interface_rejected_candidate_ids", "mask_candidate_ids",
    "policy_selected_candidate_ids", "mask_suppressed_raw_ranks", "face_candidate_ids",
]
CANDIDATE_FIELDS = [
    "time_s", "frame_index", "candidate_id", "source", "box_x1", "box_y1",
    "box_x2", "box_y2", "proposal_score_uncalibrated",
    "editorial_score_uncalibrated", "model_selected", "online_recommended",
    "stable_track_id", "startup_rejected", "policy_selected", "detector_label",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_path(explicit: Path | None) -> Path:
    paths = [explicit] if explicit else [HERE / "models" / "editorial_v3_candidate.pt"]
    matching = [p for p in paths if p and p.is_file() and sha256(p) == MODEL_SHA256]
    if len(matching) != 1:
        raise RuntimeError(f"Expected exactly one matching editorial_v3_candidate.pt; found {len(matching)}. Use --model if needed.")
    return matching[0].resolve()


def resize(bgr):
    height, width = bgr.shape[:2]
    scale = min(1.0, RULES["frame_max_side"] / max(height, width))
    return cv2.resize(bgr, (round(width * scale), round(height * scale))) if scale < 1 else bgr


def purple_proposals(pred, frame):
    """Development heuristic: a localized purple anchor plus an uncovered cluster."""
    height, width = frame.shape[:2]
    mask = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), (115, 35, 20), (175, 255, 225))
    anchor = None
    anchor_score = None
    for box, score in zip(pred["boxes"], pred["scores"]):
        if float(score) < 0.05:
            break
        x1, y1, x2, y2 = (int(v) for v in box.tolist())
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
        area = max(0, x2 - x1) * max(0, y2 - y1)
        if not (0.02 <= area / (width * height) <= 0.22):
            continue
        if float((mask[y1:y2, x1:x2] > 0).mean()) >= 0.6:
            anchor, anchor_score = (x1, y1, x2, y2), float(score)
            break
    if anchor is None:
        return []
    x1, y1, x2, y2 = anchor
    mask[max(0, y1 - 5):min(height, y2 + 5), max(0, x1 - 5):min(width, x2 + 5)] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    result = [{"box": list(map(float, anchor)), "score": anchor_score, "source": "rescued_detector"}]
    components = sorted((s for s in stats[1:] if s[4] >= 0.015 * width * height), key=lambda s: -s[4])
    if components:
        xx, yy, ww, hh, _ = components[0]
        if ww >= 0.06 * width and hh >= 0.08 * height:
            result.append({
                "box": [float(max(0, xx - 5)), float(max(0, yy - round(0.055 * height))),
                        float(min(width, xx + ww + 5)), float(min(height, yy + hh + 5))],
                "score": 0.25, "source": "color_component",
            })
    return result


def split_merged_candidate(pred, frame, detector, weights, parent):
    """Retest two spatial parts when a high-confidence box contains another detection.

    The detector's classification head sometimes merges touching subjects. The
    internal lower-score box is only a trigger; both returned boxes are inferred
    again from current-frame crops and remain auditable candidates.
    """
    box = parent["box"]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if bw < 1.6 * bh or parent["score"] < 0.8:
        return []
    trigger = None
    for other, score, label in zip(pred["boxes"][1:], pred["scores"][1:], pred["labels"][1:]):
        s = float(score)
        if s < 0.05:
            break
        ob = [float(v) for v in other.tolist()]
        area_ratio = box_area(ob) / max(1.0, box_area(box))
        cx = (ob[0] + ob[2]) / 2
        if (int(label) == int(pred["labels"][0]) and 0.08 <= area_ratio <= 0.7
                and x1 + 0.6 * bw <= cx <= x2 + 0.1 * bw
                and overlap(ob, box) > 0.03):
            trigger = ob
            break
    if trigger is None:
        return []
    height, width = frame.shape[:2]
    mx = (x1 + x2) / 2
    my = (y1 + y2) / 2
    top = (trigger[1] + trigger[3]) / 2 <= my
    windows = [
        [x1 - .1*bw, y1 - .3*bh, mx + .15*bw, y2 + .3*bh],
        [mx - .15*bw, y1 - .3*bh if top else my - .1*bh,
         x2 + .1*bw, my + .1*bh if top else y2 + .3*bh],
    ]
    found = []
    for coords in windows:
        xx1, yy1, xx2, yy2 = [int(round(v)) for v in coords]
        xx1, yy1, xx2, yy2 = max(0, xx1), max(0, yy1), min(width, xx2), min(height, yy2)
        if xx2 <= xx1 or yy2 <= yy1:
            return []
        crop = Image.fromarray(cv2.cvtColor(frame[yy1:yy2, xx1:xx2], cv2.COLOR_BGR2RGB))
        with torch.inference_mode():
            result = detector([weights.transforms()(crop)])[0]
        if not len(result["scores"]) or float(result["scores"][0]) < 0.5:
            return []
        rb = [float(v) for v in result["boxes"][0].tolist()]
        found.append({"box": [rb[0]+xx1, rb[1]+yy1, rb[2]+xx1, rb[3]+yy1],
                      "score": float(result["scores"][0]), "source": "tile_split_detector",
                      "label": int(result["labels"][0])})
    if overlap(found[0]["box"], found[1]["box"]) > 0.45:
        return []
    return found


def extend_class_agnostic_region(frame, box):
    """Follow a slender RPN region through the current frame with GrabCut.

    This changes localization only. It uses no video identity, future frame,
    reviewed box, detector class label, or fixed absolute subject area.
    """
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if bh < 1.5 * bw or bh <= 0:
        return box, "rpn_class_agnostic"
    rx1 = max(0, int(x1 - .2 * bw))
    rx2 = min(width, int(x2 + .35 * bw))
    ry1 = max(0, int(y1 - .1 * bh))
    ry2 = min(height, int(y2 + 1.2 * bh))
    if rx2 - rx1 < 5 or ry2 - ry1 < 5:
        return box, "rpn_class_agnostic"
    mask = np.zeros((height, width), np.uint8)
    mask[ry1:ry2, rx1:rx2] = cv2.GC_PR_FGD
    fx1, fy1 = int(x1 + .05*bw), int(y1 + .02*bh)
    fx2, fy2 = int(x2 - .05*bw), int(y2 - .02*bh)
    if fx2 <= fx1 or fy2 <= fy1:
        return box, "rpn_class_agnostic"
    mask[fy1:fy2, fx1:fx2] = cv2.GC_FGD
    background = np.zeros((1, 65), np.float64)
    foreground = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(frame, mask, None, background, foreground, 4, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return box, "rpn_class_agnostic"
    binary = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    if count <= 1:
        return box, "rpn_class_agnostic"
    cx, cy = int((x1+x2)/2), int((y1+y2)/2)
    component = labels[min(height-1,cy), min(width-1,cx)]
    if component == 0:
        return box, "rpn_class_agnostic"
    xx, yy, ww, hh, _ = stats[component]
    if hh < bh or ww > 2.5*bw or yy > y1 + .1*bh:
        return box, "rpn_class_agnostic"
    return [float(xx), float(yy), float(xx+ww), float(yy+hh)], "rpn_grabcut_extended"


def whole_from_neighboring_parts(frame, items):
    """Recover one tall connected object around two adjacent detected parts.

    The detector label only establishes that the two seeds have the same type;
    no category is required for editorial recommendation. GrabCut and geometry
    decide whether the current frame contains a larger connected structure.
    """
    height, width = frame.shape[:2]
    for i, a in enumerate(items[:4]):
        if a.get("label") is None or a["score"] < 0.7:
            continue
        ax1, ay1, ax2, ay2 = a["box"]
        for b in items[i+1:4]:
            if b.get("label") != a["label"] or b["score"] < 0.7:
                continue
            bx1, by1, bx2, by2 = b["box"]
            vertical_overlap = max(0.0, min(ay2, by2) - max(ay1, by1))
            if vertical_overlap < 0.6 * min(ay2-ay1, by2-by1):
                continue
            gap = max(0.0, max(ax1, bx1) - min(ax2, bx2))
            if gap > 1.5 * max(ax2-ax1, bx2-bx1):
                continue
            x1, y1 = min(ax1,bx1), min(ay1,by1)
            x2, y2 = max(ax2,bx2), max(ay2,by2)
            span = x2-x1
            if (span <= 0 or span < 1.2 * max(ax2-ax1,bx2-bx1)
                    or span < 1.4 * (y2-y1)):
                continue
            cx, cy = (x1+x2)/2, (y1+y2)/2
            rx1, rx2 = max(0,int(x1-.75*span)), min(width,int(x2+.75*span))
            ry1, ry2 = max(0,int(cy-4.5*span)), min(height,int(cy+5.8*span))
            fx1, fx2 = max(rx1,int(x1-.05*span)), min(rx2,int(x2+.05*span))
            fy1, fy2 = max(ry1,int(cy-1.3*span)), min(ry2,int(cy+2.5*span))
            if rx2-rx1<5 or ry2-ry1<5 or fx2<=fx1 or fy2<=fy1:
                continue
            mask = np.zeros((height,width),np.uint8)
            mask[ry1:ry2,rx1:rx2] = cv2.GC_PR_FGD
            mask[fy1:fy2,fx1:fx2] = cv2.GC_FGD
            bg=np.zeros((1,65),np.float64);fg=np.zeros((1,65),np.float64)
            try:
                cv2.setRNGSeed(RULES["opencv_rng_seed"])
                cv2.grabCut(frame,mask,None,bg,fg,4,cv2.GC_INIT_WITH_MASK)
            except cv2.error:
                continue
            binary=np.where((mask==cv2.GC_FGD)|(mask==cv2.GC_PR_FGD),255,0).astype(np.uint8)
            count,labels,stats,_=cv2.connectedComponentsWithStats(binary)
            if count <= 1:
                continue
            component=int(labels[min(height-1,int(cy)),min(width-1,int(cx))])
            if component==0:
                continue
            xx,yy,ww,hh,_=stats[component]
            if hh < 3*span or ww > 2.5*span or hh < 2*ww:
                continue
            top=max(0,yy-.12*hh)
            box=[float(xx),float(top),float(xx+ww),float(yy+hh)]
            if box_area(box) > RULES["frame_area_max"]*width*height:
                continue
            if (box[0] <= .01*width or box[1] <= .01*height
                    or box[2] >= .99*width or box[3] >= .99*height):
                continue
            return {"box":box,"score":0.25,"source":"paired_part_grabcut","label":None}
    return None


def tracked_whole_from_current_frame(frame, track, items):
    """Re-segment a previously chosen connected whole when only a part is detected."""
    if not track["alive"] or track.get("origin_source") != "paired_part_grabcut":
        return None
    height,width=frame.shape[:2]
    x1,y1,x2,y2=track["last_verified_box"]
    bw,bh=x2-x1,y2-y1
    if bw<=0 or bh<2*bw:
        return None
    corroborated=any(
        item.get("label") is not None
        and box_area(item["box"]) < .25*box_area(track["last_verified_box"])
        and overlap(item["box"],track["last_verified_box"]) > 0
        and min(item["box"][2],x2)-max(item["box"][0],x1) > 0
        and min(item["box"][3],y2)-max(item["box"][1],y1) > 0
        for item in items)
    if not corroborated:
        return None
    if any(item["source"]=="paired_part_grabcut"
           and overlap(item["box"],track["last_verified_box"])>.5 for item in items):
        return None
    rx1,rx2=max(0,int(x1-.2*bw)),min(width,int(x2+.2*bw))
    ry1,ry2=max(0,int(y1-.05*bh)),min(height,int(y2+.05*bh))
    fx1,fx2=int(x1+.2*bw),int(x2-.2*bw)
    fy1,fy2=int(y1+.15*bh),int(y2-.15*bh)
    if rx2-rx1<5 or ry2-ry1<5 or fx2<=fx1 or fy2<=fy1:
        return None
    mask=np.zeros((height,width),np.uint8)
    mask[ry1:ry2,rx1:rx2]=cv2.GC_PR_FGD
    mask[fy1:fy2,fx1:fx2]=cv2.GC_FGD
    bg=np.zeros((1,65),np.float64);fg=np.zeros((1,65),np.float64)
    try:
        cv2.setRNGSeed(RULES["opencv_rng_seed"])
        cv2.grabCut(frame,mask,None,bg,fg,4,cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None
    binary=np.where((mask==cv2.GC_FGD)|(mask==cv2.GC_PR_FGD),255,0).astype(np.uint8)
    count,labels,stats,_=cv2.connectedComponentsWithStats(binary)
    if count<=1:
        return None
    cx,cy=int((x1+x2)/2),int((y1+y2)/2)
    component=int(labels[min(height-1,cy),min(width-1,cx)])
    if component==0:
        return None
    xx,yy,ww,hh,_=stats[component]
    if hh<.7*bh or ww>2*bw:
        return None
    anchor=track.get("anchor_box",track["last_verified_box"])
    anchor_w,anchor_h=anchor[2]-anchor[0],anchor[3]-anchor[1]
    reference=track["box"]
    ref_cx=(reference[0]+reference[2])/2
    component_cx=xx+ww/2
    center_x=max(ref_cx-.1*anchor_w,min(component_cx,ref_cx+.1*anchor_w))
    final_width=min(max(float(ww),.9*anchor_w),1.25*anchor_w)
    top=max(0,yy-.12*hh)
    top=max(reference[1]-.05*anchor_h,min(top,reference[1]+.05*anchor_h))
    top=max(top,anchor[1]-.05*anchor_h)
    bottom=max(reference[3]-.05*anchor_h,min(yy+hh,reference[3]+.05*anchor_h))
    bottom=min(bottom,anchor[3]+.03*anchor_h)
    box=[float(center_x-final_width/2),float(top),
         float(center_x+final_width/2),float(bottom)]
    if (box[0]<=.01*width or box[1]<=.01*height
            or box[2]>=.99*width or box[3]>=.99*height):
        return None
    return {"box":box,"score":0.25,"source":"tracked_whole_grabcut","label":None}


def proposals(pred, frame, detector=None, tensor=None, weights=None, tracks=None):
    height, width = frame.shape[:2]
    items = []
    for box, score, label in zip(pred["boxes"], pred["scores"], pred["labels"]):
        if float(score) < RULES["detector_score_min"] or len(items) >= RULES["candidate_cap"]:
            break
        bounds = [float(v) for v in box.tolist()]
        area = max(0, bounds[2] - bounds[0]) * max(0, bounds[3] - bounds[1])
        if area / (width * height) > RULES["frame_area_max"]:
            continue
        if any(overlap(bounds, other["box"]) >= RULES["duplicate_iou"] for other in items):
            continue
        items.append({"box": bounds, "score": float(score), "source": "fasterrcnn",
                      "label": int(label)})
    for extra in purple_proposals(pred, frame):
        if len(items) >= RULES["candidate_cap"]:
            break
        if any(overlap(extra["box"], item["box"]) > 0.5 for item in items):
            continue
        items.append(extra)
    if items and detector is not None and weights is not None and len(items) <= RULES["candidate_cap"] - 2:
        split = split_merged_candidate(pred, frame, detector, weights, items[0])
        if split:
            # Remove the merged parent so it cannot consume a third track slot.
            items = split + items[1:]
    if RULES["paired_part_whole_proposal"]:
        whole=whole_from_neighboring_parts(frame,items)
        if whole is not None:
            items=[whole]+items[:RULES["candidate_cap"]-1]
    detector_matches_track = any(
        track["alive"] and any(
            overlap(previous, item["box"]) >= RULES["online_match_iou_min"] or
            math.hypot(
                (previous[0] + previous[2] - item["box"][0] - item["box"][2]) / 2,
                (previous[1] + previous[3] - item["box"][1] - item["box"][3]) / 2,
            ) <= RULES["carry_max_center_shift_fraction"] * math.hypot(width, height)
            for previous in (track["box"], track["last_verified_box"])
            for item in items)
        for track in (tracks or []))
    if (RULES["rpn_sparse_rescue"] and detector is not None and tensor is not None
            and len(items) <= 2 and not detector_matches_track):
        # Class agnostic detector proposals can retain static subjects that the
        # COCO classification head rejects. Add at most one distinct region.
        with torch.inference_mode():
            transformed, _ = detector.transform([tensor], None)
            maps = detector.backbone(transformed.tensors)
            regions, _ = detector.rpn(transformed, maps, None)
            recovered = detector.transform.postprocess(
                [{"boxes": regions[0]}], transformed.image_sizes, [(height, width)])[0]["boxes"]
        prior_largest = max((box_area(item["box"]) for item in items), default=0.0)
        for region in recovered[:40]:
            box = [float(v) for v in region.tolist()]
            area = box_area(box)
            if area > RULES["frame_area_max"] * width * height or area < 2.5 * max(prior_largest, 1.0):
                continue
            if any(overlap(box, item["box"]) >= 0.35 for item in items):
                continue
            box, source = extend_class_agnostic_region(frame, box)
            items.append({"box": box, "score": 0.25, "source": source, "label": None})
            break
    for track in (tracks or []):
        guided=tracked_whole_from_current_frame(frame,track,items)
        if guided is not None and not any(overlap(guided["box"],item["box"])>.55 for item in items):
            items=[guided]+items[:RULES["candidate_cap"]-1]
            break
    for index, item in enumerate(items, 1):
        item["id"] = str(index)
    return items


def causal_history(box, area, width, height, time_s, past):
    cx, cy = (box[0] + box[2]) / (2 * width), (box[1] + box[3]) / (2 * height)
    seen = []
    for old_time, old_box in past:
        ox, oy = (old_box[0] + old_box[2]) / (2 * width), (old_box[1] + old_box[3]) / (2 * height)
        if math.hypot(cx - ox, cy - oy) < 0.12:
            old_area = max(0, old_box[2] - old_box[0]) * max(0, old_box[3] - old_box[1]) / (width * height)
            seen.append((old_time, old_area))
    if not seen:
        return [0.0, 0.0, area, 0.0]
    return [min(1, (time_s - min(x[0] for x in seen)) / 20),
            min(1, len(set(x[0] for x in seen)) / 5),
            max([area] + [x[1] for x in seen]), 1.0]


def feature_data(detector, weights, frame, items, time_s, past, cached=None):
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    width, height = image.size
    boxes = [item["box"] for item in items]
    box_rows = [dict(zip(("x1", "y1", "x2", "y2"), box)) for box in boxes]
    with torch.inference_mode():
        vectors = encode_frame(detector, weights, image, box_rows, cached=cached)
    scene = vectors[-1]
    features = []
    for j, item in enumerate(items):
        geom = candidate_geometry(item["box"], boxes, item["score"], width, height)
        history = causal_history(item["box"], geom[0], width, height, time_s, past)
        features.append((vectors[2 * j], vectors[2 * j + 1], scene,
                         torch.tensor(geom + history, dtype=torch.float32)))
    return {"items": items, "features": features, "scene": scene}


def model_scores(net, data):
    features = data["features"]
    if features:
        a, b, c, g = (torch.stack([x[i] for x in features]) for i in range(4))
    else:
        a, b, c, g = torch.zeros(1, 1024), torch.zeros(1, 1024), data["scene"][None], torch.zeros(1, 10)
    with torch.inference_mode():
        logits, branch = net(a, b, c, g, has_candidates=bool(features))
    return logits.sigmoid().tolist()[:len(features)], branch.softmax(0).tolist()


def associate(tracks, items, frame, data):
    height, width = frame.shape[:2]
    pairs = []
    for track in tracks:
        if not track["alive"]:
            continue
        old = track["last_verified_box"]
        for item in items:
            if ((track.get("origin_source") == "cat_part_whole") !=
                    (item["source"] == "cat_part_whole")):
                continue
            if ((track.get("origin_source") == "color_whole_object") !=
                    (item["source"] == "color_whole_object")):
                continue
            if (track.get("origin_source") == "yunet_face" and track["miss_streak"] >= 2
                    and item.get("label") == 1
                    and any(other is not track and other["alive"]
                            and other.get("label") == 1 and other["miss_streak"] <= 1
                            and overlap(other["last_verified_box"], item["box"]) >= .10
                            for other in tracks)):
                # An old face identity must not reclaim the same person from
                # a recently verified, continuously visible person track.
                continue
            if (track.get("origin_source") == "yunet_face"
                    and item["source"].startswith("rpn_")):
                # A broad class-agnostic region around the face is not a
                # verified replacement for a compact person identity.
                continue
            if (track.get("origin_source") == "yunet_face"
                    and item["source"] == "fasterrcnn"
                    and any(other["source"] == "maskrcnn" and other.get("label") == 1
                            and other["score"] >= .65
                            and overlap(old, other["box"]) >= .08
                            for other in items)):
                # Prefer a segmented person over a broad, partly overlapping
                # upper-body detection in this frame.
                continue
            box = item["box"]
            person_full_relink = False
            if (RULES["person_mask_full_box_relink"]
                    and track.get("label") == item.get("label") == 1
                    and item.get("source") == "maskrcnn" and item["score"] >= .55
                    and track.get("signature") is not None
                    and overlap(old, box) >= .20):
                signature = patch_signature(frame, box)
                person_full_relink = (signature is not None and
                    float(np.dot(track["signature"], signature)) >= .85)
            if (RULES["mask_cat_identity_guard"]
                    and track.get("origin_source") == item.get("source") == "maskrcnn"
                    and track.get("label") == item.get("label") == 17
                    and track.get("signature") is not None):
                current_signature = patch_signature(frame, box)
                if (current_signature is None or
                        float(np.dot(track["signature"], current_signature)) < .65):
                    continue
            if (track.get("label") in (1, 17) and item.get("label") in (1, 17)
                    and track["label"] != item["label"]
                    and track.get("label_score", 0) >= .7 and item["score"] >= .7):
                continue
            if (RULES["track_identity_appearance_guard"] and not person_full_relink
                    and identity_conflict(track, item, data)):
                continue
            shift = math.hypot((box[0] + box[2] - old[0] - old[2]) / 2,
                               (box[1] + box[3] - old[1] - old[3]) / 2)
            if (not person_full_relink and
                    shift > RULES["tracker_max_center_shift_fraction"] * math.hypot(width, height)):
                continue
            iou = max(overlap(track["box"], box), overlap(old, box)) if track["miss_streak"] <= 1 else overlap(old, box)
            if iou < RULES["online_match_iou_min"] and track["miss_streak"] <= 1:
                previous_area = box_area(old)
                size_ratio = box_area(box) / max(previous_area, 1.0)
                signature = patch_signature(frame, box)
                similarity = (float(np.dot(signature, track["signature"]))
                              if signature is not None and track.get("signature") is not None else 0.0)
                close_match = (shift <= RULES["carry_max_center_shift_fraction"] * math.hypot(width, height)
                               and similarity >= 0.65)
                fast_match = (item["source"] == "fasterrcnn"
                              and shift <= 0.12 * math.hypot(width, height)
                              and similarity >= 0.90)
                roi_similarity=float(torch.dot(track["visual_signature"],
                                               data["features"][int(item["id"])-1][0]))
                visual_fast=(item["source"]=="fasterrcnn"
                             and shift<=.12*math.hypot(width,height)
                             and roi_similarity>=.75)
                if 0.4 <= size_ratio <= 2.5 and (close_match or fast_match or visual_fast):
                    iou = RULES["online_match_iou_min"] + 0.01 * similarity
            pairs.append((iou, track["id"], item["id"]))
    pairs.sort(reverse=True)
    mapping, used = {}, set()
    for iou, track_id, candidate_id in pairs:
        if iou < RULES["online_match_iou_min"]:
            break
        if track_id not in mapping and candidate_id not in used:
            mapping[track_id] = (candidate_id, iou)
            used.add(candidate_id)
    # A face-only identity may remain briefly dormant after a cut. If another
    # track already claims the same visible person's segmented body, do not
    # let the duplicate face consume a recommendation slot this checkpoint.
    for track_id, (candidate_id, _) in list(mapping.items()):
        face = next(item for item in items if item["id"] == candidate_id)
        if face["source"] != "yunet_face":
            continue
        if any(other_id != track_id
               and (body := next(item for item in items if item["id"] == other_cid))["source"] == "maskrcnn"
               and body.get("label") == 1 and overlap(face["box"], body["box"]) >= .20
               for other_id, (other_cid, _) in mapping.items()):
            used.remove(candidate_id)
            del mapping[track_id]
    # A nearby partial box can overlap the previous checkpoint more than the
    # complete subject after a camera turn. Before transferring the identity
    # to that small box, compare full-sized candidates of the same class with
    # the subject's last verified appearance. Leave the track hidden if neither
    # candidate is convincing; do not start a new identity from this rule.
    if RULES["mature_track_size_collapse_guard"]:
        for track in tracks:
            if not track["alive"] or track["id"] not in mapping:
                continue
            cid, _ = mapping[track["id"]]
            chosen = next(item for item in items if item["id"] == cid)
            old = track["last_verified_box"]
            old_area = box_area(old)
            if not old_area or box_area(chosen["box"]) >= .45 * old_area:
                continue
            old_sig = track.get("signature")
            if old_sig is None or track.get("label") is None:
                continue
            chosen_sig = patch_signature(frame, chosen["box"])
            chosen_similarity = float(np.dot(old_sig, chosen_sig)) if chosen_sig is not None else 0.0
            alternatives = []
            for item in items:
                if (item["id"] in used or item.get("label") is None
                        or item["label"] != track["label"] or item["score"] < .8):
                    continue
                box = item["box"]
                ratio = box_area(box) / old_area
                if not .55 <= ratio <= 1.8:
                    continue
                shift = math.hypot((box[0] + box[2] - old[0] - old[2]) / 2,
                                   (box[1] + box[3] - old[1] - old[3]) / 2)
                if shift > .12 * math.hypot(width, height):
                    continue
                sig = patch_signature(frame, box)
                similarity = float(np.dot(old_sig, sig)) if sig is not None else 0.0
                if similarity >= .82 and similarity >= chosen_similarity + .12:
                    alternatives.append((similarity, item["score"], item))
            if alternatives:
                _, _, best = max(alternatives, key=lambda row: (row[0], row[1]))
                used.remove(cid)
                used.add(best["id"])
                mapping[track["id"]] = (best["id"], max(overlap(track["box"], best["box"]), overlap(old, best["box"])))
            elif (RULES["sudden_size_collapse_hide"]
                  and box_area(chosen["box"]) < .3 * old_area
                  and not (track.get("label") == chosen.get("label") == 1
                           and chosen["source"] == "maskrcnn" and chosen["score"] >= .8
                           and chosen["box"][1] <= .25 * height
                           and chosen_similarity >= .8)):
                # One checkpoint cannot transfer a large established animal
                # to a contained infant box. Keep the old ID dormant; the
                # smaller visible instance may start a separate track.
                used.remove(cid)
                del mapping[track["id"]]
    return mapping, used


def patch_signature(frame, box):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = map(int, box)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
    if x2 - x1 < 3 or y2 - y1 < 3:
        return None
    patch = cv2.resize(frame[y1:y2, x1:x2], (32, 32), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [12, 8], [0, 180, 0, 256])
    return cv2.normalize(hist, hist).flatten()


def identity_conflict(track, item, data):
    """Reject a proposed identity transfer when frozen ROI features disagree."""
    previous=track.get("visual_signature")
    if previous is None:
        return False
    current=data["features"][int(item["id"])-1][0]
    similarity=float(torch.dot(previous,current))
    return similarity < .50 and item.get("editorial_score",0.0) < .50


def appearance(track, frame):
    current = patch_signature(frame, track["box"])
    if current is None or track.get("signature") is None:
        return 0.0
    return float(np.dot(current, track["signature"]))


def visual_carry_similarity(detector, weights, frame, track, cached=None):
    box = track["box"]
    row = dict(zip(("x1", "y1", "x2", "y2"), box))
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    with torch.inference_mode():
        vector = encode_frame(detector, weights, image, [row], cached=cached)[0]
    return float(torch.dot(vector, track["visual_signature"]))


def reliable_box(track, frame):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = track["box"]
    previous = track["last_verified_box"]
    area = max(0, x2 - x1) * max(0, y2 - y1)
    old_area = max(0, previous[2] - previous[0]) * max(0, previous[3] - previous[1])
    shift = math.hypot((x1 + x2 - previous[0] - previous[2]) / 2,
                       (y1 + y2 - previous[1] - previous[3]) / 2)
    return (x1 >= 0 and y1 >= 0 and x2 <= width and y2 <= height
            and old_area > 0 and 0.45 <= area / old_area <= 2.2
            and shift <= RULES["carry_max_center_shift_fraction"] * math.hypot(width, height)
            and appearance(track, frame) >= RULES["tracker_appearance_min"])


def duplicate_subject(a, b):
    if overlap(a, b) >= RULES["online_duplicate_iou"]:
        return True
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2-x1) * max(0, y2-y1)
    smaller = min(max(0, a[2]-a[0])*max(0, a[3]-a[1]),
                  max(0, b[2]-b[0])*max(0, b[3]-b[1]))
    if smaller > 0 and intersection / smaller >= 0.9:
        return True
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    large, small = (a, b) if area_a >= area_b else (b, a)
    center = ((small[0]+small[2])/2, (small[1]+small[3])/2)
    return (smaller > 0 and max(area_a, area_b) / smaller >= 1.5
            and intersection / smaller >= 0.3
            and large[0] <= center[0] <= large[2]
            and large[1] <= center[1] <= large[3])


def distinct_visible_people(item, other, data):
    """Keep visibly different people separate even when one box nests in another."""
    if (item.get("label") != 1 or other.get("label") != 1
            or min(item["editorial_score"], other["editorial_score"]) < .8
            or overlap(item["box"], other["box"]) >= .55):
        return False
    first = data["features"][int(item["id"])-1][0]
    second = data["features"][int(other["id"])-1][0]
    return float(torch.dot(first, second)) < .55


def online_duplicate(item, other, data):
    if (item.get("source") == "cat_part_whole" and other["id"] in item["component_ids"]
            or other.get("source") == "cat_part_whole" and item["id"] in other["component_ids"]):
        # Users may select the head, the body, or a single whole-cat anchor.
        return False
    if item.get("source") == other.get("source") == "maskrcnn":
        return mask_iou(item["mask_bits"], other["mask_bits"]) >= .45
    same_class_overlap = (item.get("label") is not None
                          and item.get("label") == other.get("label")
                          and overlap(item["box"], other["box"]) >= .45)
    return ((duplicate_subject(item["box"], other["box"]) or same_class_overlap)
            and not distinct_visible_people(item, other, data))


def box_area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def start_mil_tracker(frame, box, source):
    """Use an interior tracking seed if a whole-object box is too wide for MIL."""
    x1,y1,x2,y2 = box
    seed = tuple(round(v) for v in (x1,y1,x2-x1,y2-y1))
    if seed[2] <= 0 or seed[3] <= 0:
        raise ValueError(f"invalid tracking seed {seed}")
    tracker = cv2.TrackerMIL_create()
    try:
        tracker.init(frame,seed)
        return tracker, seed, None
    except cv2.error:
        if source != "color_whole_object":
            raise
    width, height = x2-x1, y2-y1
    interior = (round(x1+.2*width), round(y1+.1*height),
                round(.6*width), round(.8*height))
    tracker = cv2.TrackerMIL_create()
    tracker.init(frame,interior)
    sx,sy,sw,sh = interior
    offset = (x1-sx,y1-sy,x2-(sx+sw),y2-(sy+sh))
    return tracker, interior, offset


def box_coverage(inner, outer):
    """Fraction of a candidate box covered by another box."""
    intersection = (max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
                    * max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1])))
    return intersection / max(box_area(inner), 1.0)


def mask_iou(a, b):
    intersection = int(np.count_nonzero(a & b))
    union = int(np.count_nonzero(a | b))
    return intersection / union if union else 0.0


def add_mask_candidates(items, frame, mask_model, tracks):
    height, width = frame.shape[:2]
    primary = [item for item in items if item["source"] == "fasterrcnn"]
    crowded = any(overlap(a["box"], b["box"]) >= .10
                  for index, a in enumerate(primary) for b in primary[index+1:])
    if RULES["same_class_crowd_mask_probe"]:
        counts = {label: sum(item.get("label") == label for item in primary)
                  for label in {item.get("label") for item in primary}}
        crowded = crowded or any(count >= 3 and label in range(16, 26)
                                 for label, count in counts.items())
    if (RULES["historical_same_class_mask_probe"] and len(primary) == 1
            and primary[0].get("label") in range(16, 26)):
        # A current composite proposal can conceal several subjects that had
        # separate identities in earlier checkpoints. Probe instances again
        # when at least two still-live same-class tracks intersect it.
        composite = primary[0]
        crowded = crowded or sum(
            bool(track["alive"] and track.get("label") == composite["label"]
                 and overlap(track["last_verified_box"], composite["box"]) >= .05)
            for track in tracks) >= 2
    if not RULES["mask_instance_candidates"] or not (height >= 1.5 * width or crowded):
        return items, [], []
    tensor = torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).copy()).permute(2, 0, 1).float() / 255
    with torch.inference_mode():
        result = mask_model([tensor])[0]
    instances = []
    suppressed = []
    for rank, (box, score, label, mask) in enumerate(zip(result["boxes"], result["scores"],
                                                        result["labels"], result["masks"]), 1):
        if float(score) < .5 or rank > 12:
            break
        binary = mask[0].numpy() >= .5
        ys, xs = np.where(binary)
        if len(xs) < .002 * height * width:
            continue
        bounds = [float(xs.min()), float(ys.min()), float(xs.max()+1), float(ys.max()+1)]
        if any(mask_iou(binary, other["mask_bits"]) >= .5 for other in instances):
            suppressed.append(f"{rank}:same_mask")
            continue
        instances.append({"box": bounds, "score": float(score), "source": "maskrcnn",
                          "label": int(label), "mask_bits": binary,
                          "mask_pixels": int(len(xs)), "raw_rank": rank})
    if RULES["mask_composite_suppression"]:
        kept = []
        for item in instances:
            area = box_area(item["box"])
            if area > RULES["frame_area_max"] * height * width:
                suppressed.append(f"{item['raw_rank']}:frame_filling")
                continue
            x1, y1, x2, y2 = item["box"]
            if (RULES["mask_person_fragment_guard"] and height >= 1.5 * width
                    and item["label"] == 1 and y1 >= .45 * height
                    and y2 >= .86 * height and area <= .35 * height * width
                    and (x1 <= .01 * width or x2 >= .99 * width)):
                suppressed.append(f"{item['raw_rank']}:border_fragment")
                continue
            # A mask whose bounding rectangle spans the centers of two other
            # substantial, separately segmented peers is unsuitable as one
            # individual's box. A small infant inside an adult's region is
            # handled separately: it is not a same-sized peer.
            peers = [other for other in instances
                     if other is not item and other["label"] == item["label"]
                     and other["score"] >= .7
                     and other["mask_pixels"] >= .35 * item["mask_pixels"]
                     and x1 <= (other["box"][0] + other["box"][2]) / 2 <= x2
                     and y1 <= (other["box"][1] + other["box"][3]) / 2 <= y2]
            if RULES["mask_peer_composite_guard"] and len(peers) >= 2:
                suppressed.append(f"{item['raw_rank']}:peer_composite")
                continue
            # A broad mask which contains a separately detected instance of
            # the same class is not a reliable single-object box. Mask IoU
            # alone misses this case because the broad mask has many pixels.
            nested = any(
                other is not item and other["label"] == item["label"]
                and other["score"] >= (.55 if item["label"] == 1 else .7)
                and area >= 1.4 * box_area(other["box"])
                # A tiny occluded child can legitimately sit within the
                # larger subject's box. Near-sized overlapping masks are
                # stronger evidence that the large mask merged individuals.
                and item["mask_pixels"] <= (8.0 if item["label"] == 1 else 3.0) * other["mask_pixels"]
                and other["mask_pixels"] >= .012 * height * width
                and np.count_nonzero(item["mask_bits"] & other["mask_bits"])
                    >= .3 * other["mask_pixels"]
                for other in instances)
            if nested:
                suppressed.append(f"{item['raw_rank']}:nested_instance")
            else:
                kept.append(item)
        instances = kept
    instances = instances[:RULES["max_independent_recommendations"]]
    if len(instances) < 2 and height < 1.5 * width:
        return items, [], suppressed
    # A broad rectangular proposal must not claim the identity of several
    # separately segmented instances. A full-body box may still overlap one
    # part mask; the two-center requirement avoids rejecting it for that alone.
    def distinct_mask_centers_inside(box):
        x1, y1, x2, y2 = box
        return sum(x1 <= (mask["box"][0]+mask["box"][2])/2 <= x2
                   and y1 <= (mask["box"][1]+mask["box"][3])/2 <= y2
                   for mask in instances)

    remaining = [item for item in items if not any(
        overlap(item["box"], mask["box"]) >= .2 for mask in instances)
        and not (RULES["primary_composite_guard"] and item["source"] == "fasterrcnn"
                 and distinct_mask_centers_inside(item["box"]) >= 2)]
    combined = (instances + remaining)[:RULES["candidate_cap"]]
    for index, item in enumerate(combined, 1):
        item["id"] = str(index)
    return combined, [item["id"] for item in instances], suppressed


def add_face_candidates(items, frame, face_model, tracks):
    """Rescue a face in portrait content when segmentation missed its person.

    A face is a selectable crop of a person, not an additional person. Existing
    person masks take precedence. The upper content zone and confidence guard
    exclude the reviewed recording's bottom avatar and thumbnail strip.
    """
    height, width = frame.shape[:2]
    if not RULES["portrait_face_rescue"] or height < 1.5 * width:
        return items, []
    face_model.setInputSize((width, height))
    _, faces = face_model.detect(frame)
    if faces is None:
        return items, []
    added = []
    for face in sorted(faces, key=lambda row: -float(row[-1])):
        x, y, w, h = map(float, face[:4])
        score = float(face[-1])
        box = [max(0.0, x), max(0.0, y), min(float(width), x+w), min(float(height), y+h)]
        if (score < .80
                or box[3] > RULES["portrait_face_max_bottom_fraction"] * height
                or box[2]-box[0] < .08 * width or box[3]-box[1] < .08 * height):
            continue
        # Person masks near this face already provide a tracked subject. This
        # also avoids two recommendations when the person and face overlap.
        person_masks = [item for item in items if item["source"] == "maskrcnn"
                        and item.get("label") == 1
                        and item["box"][1] < .75 * height
                        and box_area(item["box"]) >= .04 * width * height]
        has_person_mask = any(overlap(box, item["box"]) >= .08 for item in person_masks)
        face_track_nearby = any(track["alive"] and track.get("origin_source") == "yunet_face"
                                and track.get("label") == 1
                                and overlap(box, track["last_verified_box"]) >= .10
                                for track in tracks)
        if (has_person_mask and not face_track_nearby) or (score < RULES["portrait_face_min_score"]
                                                        and not face_track_nearby):
            continue
        if len(items) >= RULES["candidate_cap"]:
            break
        candidate = {"box": box, "score": score, "source": "yunet_face", "label": 1,
                     "id": str(len(items)+1), "face_rescue": not has_person_mask}
        items.append(candidate)
        added.append(candidate["id"])
    return items, added


def interface_candidate_ids(items, frame):
    """Conservative layout guard for portrait screen recordings.

    A thin top navigation strip or a row of repeated thumbnail tiles is not a
    physical subject. This only rejects layout-like geometry; it does not
    decide whether the remaining content contains followable subjects.
    """
    height, width = frame.shape[:2]
    if not RULES["portrait_interface_guard"] or height < 1.5 * width:
        return set()
    thumbnail_row = []
    for item in items:
        x1, y1, x2, y2 = item["box"]
        bw, bh = x2 - x1, y2 - y1
        if (y1 >= .75 * height and y2 <= .91 * height
                and bh <= .11 * height and bw <= .20 * width):
            thumbnail_row.append(item)
    rejected = set()
    bottom_chrome = float(frame[round(.94 * height):round(.99 * height)].mean()) < 70
    for item in items:
        x1, y1, x2, y2 = item["box"]
        bw, bh = x2 - x1, y2 - y1
        top_navigation = (y1 <= .035 * height and y2 <= .085 * height
                          and bw >= .30 * width and bw >= 3.0 * bh)
        peers = [other for other in thumbnail_row if
                 abs((other["box"][1] + other["box"][3] - y1 - y2) / 2) <= .035 * height]
        repeated_thumbnail = item in thumbnail_row and len(peers) >= 3
        bottom_avatar = (y1 >= .9 * height and y2 <= .97 * height
                         and bw <= .18 * width and bh <= .08 * height)
        bottom_right_overlay = (RULES["bottom_right_portrait_overlay_guard"]
                                and x1 >= .55 * width and x2 >= .9 * width
                                and y1 >= .68 * height and y2 <= .92 * height
                                and bw * bh <= .08 * width * height)
        wide_bottom_chrome = (bottom_chrome and x1 <= .025 * width
                              and x2 >= .975 * width and y1 >= .35 * height
                              and y2 >= .94 * height and bh >= .25 * height)
        if (top_navigation or repeated_thumbnail or bottom_avatar
                or bottom_right_overlay or wide_bottom_chrome):
            rejected.add(item["id"])
    return rejected


def reviewed_portrait_content(items, frame):
    """Keep visible choices while suppressing tiny scene fragments beside living subjects.

    The source candidates remain in the CSV. This is an experimental online
    filter for portrait content, not a global living-only category restriction.
    """
    height, width = frame.shape[:2]
    if not RULES["portrait_reviewed_content_guard"] or height < 1.5 * width:
        return items
    area = width * height
    masks = [item for item in items if item["source"] == "maskrcnn"]
    animals = [item for item in masks if item.get("label") in range(16, 26)
               and item["score"] >= .65]
    dominant_cat = any(item.get("label") == 17 and item["score"] >= .8
                       and box_area(item["box"]) >= .25 * area for item in animals)
    def hand_like_fragment(item):
        return (dominant_cat and item.get("label") == 1
                and item["source"] == "maskrcnn" and item["editorial_score"] < .3
                and item["box"][2] >= .98 * width
                and any(cat.get("label") == 17 and box_area(cat["box"]) >= .25 * area
                        and overlap(item["box"], cat["box"]) >= .12 for cat in animals))
    people = [item for item in masks if item.get("label") == 1
              and item["score"] >= .8 and box_area(item["box"]) >= .03 * area
              and not hand_like_fragment(item)]
    kept = []
    for item in items:
        x1, y1, x2, y2 = item["box"]
        relative_area = box_area(item["box"]) / area
        label = item.get("label")
        editorial = item["editorial_score"]
        if label is not None and label in range(16, 26):
            if people and relative_area < .008 and editorial < .1:
                continue
        elif hand_like_fragment(item):
            continue
        elif item["source"] == "maskrcnn" and label != 1:
            if len(animals) >= 2 and not people:
                continue
            if dominant_cat and not people and relative_area < .01:
                continue
            if dominant_cat and not people and editorial < .5:
                continue
            if people or animals:
                narrow_edge = ((x2 - x1) < .10 * width
                               and (x1 < .03 * width or x2 > .97 * width))
                broad_floor = (relative_area > .20 and y2 > .85 * height)
                if editorial < .1 and (relative_area < .01 or narrow_edge or broad_floor):
                    continue
        elif item["source"] == "fasterrcnn" and (people or animals):
            narrow_edge = ((x2 - x1) < .10 * width
                           and (x1 < .03 * width or x2 > .97 * width))
            if editorial < .1 and narrow_edge:
                continue
        kept.append(item)
    return kept


def object_peers_for_choice(items, selected, frame):
    """Offer a separately placed lower-score peer of an already selected prop."""
    if not RULES["same_class_object_peer_choice"] or frame.shape[0] < 1.5 * frame.shape[1]:
        return selected
    height, width = frame.shape[:2]
    for item in items:
        if (item["source"] != "fasterrcnn" or item.get("label") is None
                or item["label"] in (1, *range(16, 26)) or item["score"] < .3
                or item["box"][3] > .75 * height or box_area(item["box"]) < .035 * width * height):
            continue
        for peer in selected:
            if (peer["source"] == "maskrcnn" and peer.get("label") == item["label"]
                    and peer["score"] >= .8 and overlap(peer["box"], item["box"]) < .18
                    and .45 <= box_area(item["box"]) / box_area(peer["box"]) <= 2.5):
                selected = selected + [item]
                break
    return selected


def part_whole_cat_candidate(items, frame):
    """Join two likely parts of the same cat while retaining both part choices.

    Strict vertical geometry and matching HSV appearance avoid joining distinct
    animals. This yields a box proposal, not a recovered animal segmentation.
    """
    height, width = frame.shape[:2]
    if not RULES["part_whole_animal_choice"] or height < 1.5 * width:
        return None
    heads = [item for item in items if item["source"] == "maskrcnn"
             and item.get("label") == 17 and item["score"] >= .75]
    bodies = [item for item in items if item["source"] == "fasterrcnn"
              and item.get("label") == 17 and item["score"] >= .55]
    for head in heads:
        hx1, hy1, hx2, hy2 = head["box"]
        if hy1 < .25 * height or box_area(head["box"]) > .2 * width * height:
            continue
        head_sig = patch_signature(frame, head["box"])
        for body in bodies:
            bx1, by1, bx2, by2 = body["box"]
            gap = by1 - hy2
            horizontal_overlap = max(0, min(hx2, bx2) - max(hx1, bx1))
            if not (.04 * height <= gap <= .22 * height
                    and horizontal_overlap >= .4 * min(hx2-hx1, bx2-bx1)):
                continue
            signature = patch_signature(frame, body["box"])
            if (signature is None or head_sig is None
                    or float(np.dot(head_sig, signature)) < .82):
                continue
            union = [min(hx1,bx1), hy1, max(hx2,bx2), by2]
            if box_area(union) > .55 * width * height:
                continue
            return {"box": union, "score": min(head["score"],body["score"]),
                    "source": "cat_part_whole", "label": 17,
                    "component_ids": (head["id"], body["id"]), "id": str(len(items)+1)}
    return None


def colored_whole_object_candidate(items, frame):
    """Extend a clipped product proposal to its large, uniformly colored body.

    Hue is estimated from the candidate itself; no product class or color is
    fixed. Only a component that extends substantially above the proposal is
    added, leaving the original detector outputs intact for diagnosis.
    """
    height, width = frame.shape[:2]
    if not RULES["colored_whole_object_choice"] or height < 1.5 * width:
        return None
    area = width * height
    focal_object = any(item["source"] == "maskrcnn" and item.get("label") not in (None,1)
                       and item.get("label") not in range(16,26) and item["score"] >= .9
                       and .05 * area <= box_area(item["box"]) <= .25 * area
                       for item in items)
    if not focal_object:
        return None
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    for base in items:
        if (base["source"] != "fasterrcnn" or base.get("label") in (None,1)
                or base.get("label") in range(16,26) or base["score"] < .4
                or box_area(base["box"]) < .22 * area
                or base["box"][3] > .78 * height):
            continue
        x1,y1,x2,y2 = (max(0,round(base["box"][0])),max(0,round(base["box"][1])),
                       min(width,round(base["box"][2])),min(height,round(base["box"][3])))
        crop = hsv[y1:y2,x1:x2]
        valid = (crop[:,:,1] >= 70) & (crop[:,:,2] >= 150)
        if valid.mean() < .25:
            continue
        histogram = np.bincount(crop[:,:,0][valid].ravel(),minlength=180)
        hue = int(histogram.argmax())
        hue_distance = np.abs((hsv[:,:,0].astype(np.int16)-hue+90)%180-90)
        sat_floor = max(60, int(round(.65 * np.median(crop[:,:,1][valid]))))
        mask = np.uint8((hue_distance <= 10) & (hsv[:,:,1] >= sat_floor)
                        & (hsv[:,:,2] >= 150)) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15,15),np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        candidates = []
        for component in range(1,count):
            cx,cy,cw,ch,pixels = stats[component]
            if (pixels >= .12 * area and cy <= y1-.08*height
                    and cy+ch < .78*height and cx < x2 and cx+cw > x1):
                candidates.append((pixels,[float(cx),float(cy),float(cx+cw),float(cy+ch)]))
        if candidates:
            _,box = max(candidates)
            return {"box":box,"score":.8,"source":"color_whole_object",
                    "label":base["label"],"parent_id":base["id"],"id":str(len(items)+1)}
    return None


def portrait_avatar_present(items, frame):
    """Use visible social-app chrome as a causal layout cue, not a video label."""
    height, width = frame.shape[:2]
    if height < 1.5 * width:
        return False
    return any(item["box"][0] <= .18 * width
               and item["box"][1] >= .9 * height
               and item["box"][3] <= .97 * height
               and box_area(item["box"]) < .012 * width * height
               for item in items)


def portrait_cat_tile(frame, detector, mask_model):
    """Two fixed, overlapping content crops; neither includes bottom controls.

    The first crop supplies a class proposal for a partly obscured animal; the
    second can provide a tighter instance box. Only a confident cat class is
    admitted. All coordinates are mapped to the original playback frame.
    """
    height, width = frame.shape[:2]
    crops = [
        ("tiled_fasterrcnn_cat", detector,
         (round(.15*width), round(.18*height), round(.75*width), round(.50*height))),
        ("tiled_maskrcnn_cat", mask_model,
         (0, round(.08*height), width, round(.58*height))),
    ]
    candidates = []
    for source, model, (x1, y1, x2, y2) in crops:
        patch = frame[y1:y2, x1:x2]
        tensor = torch.from_numpy(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB).copy()).permute(2, 0, 1).float() / 255
        with torch.inference_mode():
            result = model([tensor])[0]
        for box, score, label in zip(result["boxes"], result["scores"], result["labels"]):
            if float(score) < RULES["portrait_cat_tile_min_score"]:
                break
            if int(label) != 17:
                continue
            bounds = [float(box[0])+x1, float(box[1])+y1, float(box[2])+x1, float(box[3])+y1]
            if box_area(bounds) < .003 * width * height or box_area(bounds) > .3 * width * height:
                continue
            candidates.append({"box": bounds, "score": float(score), "source": source, "label": 17})
    if not candidates:
        return None
    # Prefer a sufficiently confident tight mask over a broad class proposal.
    masks = [item for item in candidates if item["source"] == "tiled_maskrcnn_cat"]
    if masks:
        return min(masks, key=lambda item: box_area(item["box"]))
    return max(candidates, key=lambda item: item["score"])


def portrait_cat_template(frame, anchor):
    """Match only a previously seen cat patch near its last location."""
    if anchor is None:
        return None
    height, width = frame.shape[:2]
    ref = anchor["template"]
    rw, rh = ref.shape[1], ref.shape[0]
    x1, y1, x2, y2 = anchor["box"]
    left = max(0, int(x1 - .2 * width))
    top = max(0, int(y1 - .12 * height))
    right = min(width, int(x2 + .2 * width))
    bottom = min(height, int(y2 + .12 * height))
    if right - left < rw or bottom - top < rh:
        return None
    gray = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    _, score, _, location = cv2.minMaxLoc(cv2.matchTemplate(gray, ref, cv2.TM_CCOEFF_NORMED))
    if score < RULES["portrait_cat_template_min_match"]:
        return None
    px, py = left + location[0], top + location[1]
    return {"box": [float(px), float(py), float(px+rw), float(py+rh)],
            "score": float(score), "source": "cat_template", "label": 17}


def cat_template_anchor(frame, item):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in item["box"]]
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    if x2 - x1 < 20 or y2 - y1 < 20:
        return None
    return {"box": [x1, y1, x2, y2],
            "template": cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).copy()}


def canonical_candidate(box, items):
    strong = [item for item in items if duplicate_subject(box, item["box"])]
    if len(strong) > 1:
        largest = max(strong, key=lambda item: (box_area(item["box"]), item["score"]))
        best = max(strong, key=lambda item: (item["editorial_score"], item["score"]))
        # A larger overlapping box can be a low-confidence duplicate that adds
        # surrounding ground or props. Keep the well-supported tighter box;
        # otherwise retain the existing preference for the complete subject.
        if (best is not largest and best["score"] >= .8
                and best["editorial_score"] >= .5
                and largest["score"] < .5 * best["score"]
                and largest["editorial_score"] + .15 < best["editorial_score"]):
            return best
        return largest
    current = strong[0]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    diagonal = math.hypot(box[2] - box[0], box[3] - box[1])
    nearby = []
    for item in items:
        other = item["box"]
        ox, oy = (other[0] + other[2]) / 2, (other[1] + other[3]) / 2
        other_diagonal = math.hypot(other[2] - other[0], other[3] - other[1])
        aspect = (box[2] - box[0]) / max(1e-6, box[3] - box[1])
        other_aspect = (other[2] - other[0]) / max(1e-6, other[3] - other[1])
        aspect_factor = max(aspect / other_aspect, other_aspect / aspect)
        if (overlap(box, other) >= RULES["local_alternative_iou_min"] and
                math.hypot(cx - ox, cy - oy) <= 0.5 * max(diagonal, other_diagonal) and
                aspect_factor >= RULES["local_alternative_aspect_ratio_factor_min"] and
                not (current["score"] >= .8 and item["score"] < .5
                     and box_area(other) < box_area(current["box"])) and
                item["editorial_score"] >= current["editorial_score"] + RULES["local_alternative_score_gain_min"]):
            nearby.append(item)
    return max(nearby, key=lambda item: item["editorial_score"]) if nearby else current


def prior_start_probe(item, probes, width, height):
    box = item["box"]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    matches = []
    for probe in probes:
        old = probe["box"]
        ox, oy = (old[0] + old[2]) / 2, (old[1] + old[3]) / 2
        distance = math.hypot(cx - ox, cy - oy)
        iou = overlap(box, old)
        if (iou >= RULES["late_start_probe_match_iou"] or
                distance <= RULES["late_start_probe_center_shift_fraction"] * math.hypot(width, height)):
            matches.append((iou, -distance, probe))
    return max(matches, key=lambda x: (x[0], x[1]))[2] if matches else None


def draw_preview(frame, items, tracks, online_ids, visible_track_ids, time_s, decision, path):
    canvas = frame.copy()
    for item in items:
        x1, y1, x2, y2 = map(round, item["box"])
        color = (0, 220, 0) if item["id"] in online_ids else (0, 155, 255)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(canvas, f"#{item['id']}", (max(0, x1), max(18, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    for track in tracks:
        if track["alive"] and track["id"] in visible_track_ids:
            x1, y1, x2, y2 = map(round, track["box"])
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 110, 50), 2)
            cv2.putText(canvas, track["id"], (max(0, x1), min(canvas.shape[0] - 5, y2 + 18)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 110, 50), 2)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 44), (0, 0, 0), -1)
    cv2.putText(canvas, f"{time_s:.2f}s {decision} green=online blue=track", (8, 29),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return cv2.imwrite(str(path), canvas)


def checkpoints(fps, frame_count, interval_s, last_index):
    indices = {0, last_index}
    n = 0
    while True:
        index = round(n * interval_s * fps)
        if index > last_index:
            break
        indices.add(index)
        n += 1
    return indices


def run(video: Path, output_dir: Path, interval_s: float, until_s: float | None,
        explicit_model: Path | None, mask_weights_path: Path, face_weights_path: Path):
    started = time.perf_counter()
    stage_times = defaultdict(float)
    counts = defaultdict(int)
    def measured(name, fn, *args, **kwargs):
        began = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            stage_times[name] += time.perf_counter() - began
            counts[name] += 1
    if not video.is_file():
        raise FileNotFoundError(video)
    if interval_s <= 0:
        raise ValueError("--interval must be positive")
    if until_s is not None and until_s < 0:
        raise ValueError("--until must be nonnegative")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "previews").mkdir(exist_ok=True)
    source_hash = sha256(video)
    weights_path = model_path(explicit_model)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    fps, frame_count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not fps or frame_count < 1:
        cap.release()
        raise RuntimeError(f"Invalid video metadata: fps={fps}, frames={frame_count}")
    reported_frame_count = frame_count
    # Some screen recorders declare one or more trailing frames that cannot
    # actually be decoded. Probe the tail before scheduling a final checkpoint.
    for index in range(frame_count - 1, max(-1, frame_count - 9), -1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        if cap.read()[0]:
            frame_count = index + 1
            break
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    final_index = frame_count - 1 if until_s is None else min(frame_count - 1, int(math.floor(until_s * fps + 1e-8)))
    schedule = checkpoints(fps, frame_count, interval_s, final_index)
    torch.set_num_threads(4)
    opencv_threads = int(os.environ.get("VIDEO_OPENCV_THREADS", "0"))
    if opencv_threads < 0:
        raise ValueError("VIDEO_OPENCV_THREADS must be nonnegative")
    if opencv_threads:
        cv2.setNumThreads(opencv_threads)
    cv2.setRNGSeed(RULES["opencv_rng_seed"])
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
    net = EditorialNet().eval()
    net.load_state_dict(checkpoint["state_dict"])
    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    detector = fasterrcnn_mobilenet_v3_large_fpn(weights=weights).eval().cpu()
    detector.requires_grad_(False)
    mask_sha = sha256(mask_weights_path)
    if not mask_sha.startswith("73cbd019"):
        raise ValueError(f"Unexpected Mask R-CNN checkpoint: {mask_sha}")
    mask_model = maskrcnn_resnet50_fpn_v2(
        weights=None, weights_backbone=None, min_size=540, max_size=960).eval().cpu()
    mask_model.load_state_dict(torch.load(mask_weights_path, map_location="cpu", weights_only=True))
    mask_model.requires_grad_(False)
    face_sha = sha256(face_weights_path)
    if face_sha != FACE_SHA256:
        raise ValueError(f"Unexpected YuNet checkpoint: {face_sha}")
    face_model = cv2.FaceDetectorYN.create(str(face_weights_path), "", (320, 320), .7, .3, 5000)
    reuse_backbone = os.environ.get("VIDEO_REUSE_BACKBONE", "0") == "1"
    version = {
        "reuse_backbone": reuse_backbone,
        "opencv_threads_requested": opencv_threads or None,
        "opencv_threads_reported": cv2.getNumThreads(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_video": str(video), "source_sha256": source_hash,
        "source_fps": fps, "source_frame_count": frame_count,
        "reported_source_frame_count": reported_frame_count,
        "processed_through_frame": final_index, "processed_through_s": final_index / fps,
        "interval_s": interval_s, "model_path": str(weights_path),
        "editorial_model_sha256": MODEL_SHA256,
        "instance_model_path": str(mask_weights_path), "instance_model_sha256": mask_sha,
        "face_model_path": str(face_weights_path), "face_model_sha256": face_sha,
        "entry_script_sha256": sha256(Path(__file__)),
        "rules": RULES, "torch": torch.__version__, "opencv": cv2.__version__,
        "score_note": "All detector, proposal, branch and editorial scores are uncalibrated; color_component proposal_score=0.25 is a feature placeholder.",
        "known_limits": [
            "Purple color-component proposals are experimental and designed on reviewed development videos.",
            "The current editorial model does not select the separate grape proposals in the reviewed purple-cabbage video.",
            "Hidden tracks do not occupy visible recommendation slots and can remain dormant for five checkpoints.",
            "One-checkpoint visible carry requires geometry, color and frozen ROI feature checks.",
            "After repeated abstention on a populated scene, new starts require temporal growth relative to prior selected proposals and previously admitted subjects; this can miss valid late entrants.",
            "Cautious startup mode currently persists until video end; scene cuts in one file may need explicit reset logic.",
            "Current-frame branch decisions can differ from online continuity decisions.",
            "No v2 training or weight update occurs in this entry point.",
            "YuNet face rescue is restricted to confident faces in portrait content; it does not establish a full-body box.",
            "Experimental social-screen filtering is conservative for nonanimal objects; validate on fresh content before release.",
            "Tiled cat proposals and appearance template are intended for brief partial occlusion, not full scene cuts.",
        ],
    }
    (output_dir / "version_config.json").write_text(json.dumps(version, ensure_ascii=False, indent=2), encoding="utf-8")
    log_path = output_dir / "run.log"

    def log(message):
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(datetime.now(timezone.utc).isoformat() + " " + message + "\n")
        print(message, flush=True)

    timeline_path = output_dir / "timeline.csv"
    candidate_path = output_dir / "candidates.csv"
    tracks, next_id, past, lost_since_checkpoint = [], 1, [], []
    abstain_checkpoints, cautious_startup, foreground_started = 0, False, False
    prior_start_probes, peak_admitted_area = [], 0.0
    social_ui_seen, cat_anchor = False, None
    log(f"START video={video} sha256={source_hash} fps={fps} frames={frame_count} "
        f"reported_frames={reported_frame_count} through={final_index} checkpoints={len(schedule)}")
    stage_times["startup"] = time.perf_counter() - started
    try:
        with timeline_path.open("x", newline="", encoding="utf-8") as timeline_stream, \
                candidate_path.open("x", newline="", encoding="utf-8") as candidate_stream:
            timeline_writer = csv.DictWriter(timeline_stream, fieldnames=TIMELINE_FIELDS)
            candidate_writer = csv.DictWriter(candidate_stream, fieldnames=CANDIDATE_FIELDS)
            timeline_writer.writeheader()
            candidate_writer.writeheader()
            for frame_index in range(final_index + 1):
                ok, original = measured("decode", cap.read)
                if not ok:
                    log(f"READ_FAILURE frame={frame_index}")
                    for pending in sorted(i for i in schedule if i >= frame_index):
                        row = dict.fromkeys(TIMELINE_FIELDS, "")
                        row.update(time_s=f"{pending / fps:.3f}", frame_index=pending, read_status="failed",
                                   decision="uncertain", model_decision="uncertain",
                                   error=f"frame {frame_index} unreadable", is_video_end=pending == frame_count - 1)
                        timeline_writer.writerow(row)
                    break
                frame = measured("resize", resize, original)
                near_black = measured("black_check", black_fraction, frame) > RULES["near_black_fraction_min"]
                if near_black:
                    for track in tracks:
                        if track["alive"]:
                            track["alive"] = False
                            lost_since_checkpoint.append(track["id"] + ":black_frame")
                if frame_index and (frame_index in schedule or len([t for t in tracks if t["alive"]]) <= 2
                                    or frame_index % RULES["tracker_update_stride_when_crowded"] == 0):
                    for track in tracks:
                        if track["alive"]:
                            if not track.get("tracker_ok", True):
                                continue
                            try:
                                good, box = measured("tracker_update", track["tracker"].update, frame)
                            except Exception as exc:
                                good, box = False, None
                                log(f"TRACK_UPDATE_ERROR frame={frame_index} track={track['id']} {type(exc).__name__}: {exc}")
                            track["tracker_ok"] = bool(good)
                            if good:
                                track["tracker_seed_box"] = box
                                dx1,dy1,dx2,dy2 = track.get("tracker_offset") or (0,0,0,0)
                                track["box"] = (box[0]+dx1, box[1]+dy1,
                                                box[0]+box[2]+dx2, box[1]+box[3]+dy2)
                            else:
                                lost_since_checkpoint.append(track["id"] + ":tracker_lost")
                if frame_index not in schedule:
                    continue
                checkpoint_started = time.perf_counter()
                previous_stage_sum = sum(stage_times.values())
                counts["checkpoint"] += 1
                time_s = frame_index / fps
                cached_features = None
                error = ""
                init_errors = []
                raw_model_selected_ids = []
                allow_initial_group = False
                ui_rejected = set()
                eligible_items = []
                mask_ids = []
                mask_suppressed = []
                face_ids = []
                try:
                    if near_black:
                        items, branch_scores, model_decision, selected = [], [0.0] * 4, "none", []
                        # A black source frame has no encoder features. Keep an
                        # empty feature record so the common checkpoint path
                        # cannot reuse the previous frame's data or reference
                        # an uninitialized local on the first frame.
                        data = {"features": []}
                    else:
                        detector_started = time.perf_counter()
                        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        with torch.inference_mode():
                            tensor = weights.transforms()(image)
                            if reuse_backbone:
                                pred, cached_features = detect_with_features(detector, tensor)
                            else:
                                pred = detector([tensor])[0]
                        stage_times["fasterrcnn_full"] += time.perf_counter() - detector_started
                        counts["fasterrcnn_full"] += 1
                        items = measured("proposal_generation", proposals, pred, frame, detector,
                                         weights.transforms()(image), weights, tracks)
                        items, mask_ids, mask_suppressed = measured("maskrcnn_fusion", add_mask_candidates,
                            items, frame, mask_model, tracks)
                        rescue_started = time.perf_counter()
                        items, face_ids = add_face_candidates(items, frame, face_model, tracks)
                        whole_cat = part_whole_cat_candidate(items, frame)
                        if whole_cat is not None and len(items) < RULES["candidate_cap"]:
                            items.append(whole_cat)
                        whole_color = colored_whole_object_candidate(items, frame)
                        if whole_color is not None and len(items) < RULES["candidate_cap"]:
                            items.append(whole_color)
                        ui_rejected = interface_candidate_ids(items, frame)
                        if (RULES["portrait_social_candidate_probe"]
                                and portrait_avatar_present(items, frame)):
                            social_ui_seen = True
                        if social_ui_seen:
                            full_cats = [item for item in items if item["id"] not in ui_rejected
                                         and item["source"] == "maskrcnn" and item.get("label") == 17
                                         and item["score"] >= .65]
                            if full_cats:
                                cat_anchor = None
                            else:
                                cat = portrait_cat_tile(frame, detector, mask_model)
                                if cat is not None:
                                    cat["id"] = str(len(items) + 1)
                                    items.append(cat)
                                    cat_anchor = cat_template_anchor(frame, cat)
                                else:
                                    carried = portrait_cat_template(frame, cat_anchor)
                                    if carried is not None:
                                        carried["id"] = str(len(items) + 1)
                                        items.append(carried)
                                        cat_anchor["box"] = carried["box"]
                                    else:
                                        cat_anchor = None
                            ui_rejected = interface_candidate_ids(items, frame)
                        eligible_items = [item for item in items if item["id"] not in ui_rejected]
                        replacement_ids = {item["parent_id"] for item in eligible_items
                                           if item["source"] == "color_whole_object"}
                        for whole in eligible_items:
                            if whole["source"] != "color_whole_object":
                                continue
                            replacement_ids.update(
                                item["id"] for item in eligible_items if item is not whole
                                and box_area(item["box"]) < .20 * box_area(whole["box"])
                                and box_coverage(item["box"], whole["box"]) >= .90)
                        eligible_items = [item for item in eligible_items
                                          if item["id"] not in replacement_ids]
                        stage_times["face_rescue_preselection"] += time.perf_counter() - rescue_started
                        counts["face_rescue_preselection"] += 1
                        data = measured("roi_features", feature_data, detector, weights, frame, items,
                                        time_s, past, cached=cached_features)
                        scores, branch_scores = measured("ranker", model_scores, net, data)
                        for item, score in zip(items, scores):
                            item["editorial_score"] = float(score)
                        if social_ui_seen:
                            # In a social-screen recording, large scenic props
                            # and avatar-like fragments should not be promoted
                            # merely because a COCO label or raw score is high.
                            height, width = frame.shape[:2]
                            def social_subject(item):
                                label, source, box = item.get("label"), item["source"], item["box"]
                                area = box_area(box) / (width * height)
                                if box[3] > .86 * height:
                                    return False
                                if source in ("tiled_fasterrcnn_cat", "tiled_maskrcnn_cat", "cat_template"):
                                    return label == 17 and item["score"] >= .65
                                if label == 1:
                                    return (source in ("maskrcnn", "yunet_face") and area <= .35
                                            and item["editorial_score"] >= .7)
                                if source != "maskrcnn":
                                    return False
                                if label in range(16, 26):
                                    threshold = .65 if label == 17 else .75
                                    return item["score"] >= threshold and .008 <= area <= .3
                                return (item["score"] >= .8 and .012 <= area <= .25
                                        and box[0] > .01 * width and box[2] < .99 * width)
                            eligible_items = [item for item in eligible_items if social_subject(item)]
                        eligible_items = reviewed_portrait_content(eligible_items, frame)
                        # When a portrait screen recording has two strong
                        # animal subjects (one may be mislabeled as person while
                        # stretching), low-editorial-score laptop/keyboard
                        # fragments remain raw candidates, not online tracks.
                        cats = [item for item in eligible_items
                                if item["source"] == "maskrcnn" and item.get("label") == 17
                                and item["score"] >= .65]
                        strong_subjects = [item for item in eligible_items
                                           if item["source"] == "maskrcnn"
                                           and item["editorial_score"] >= .7]
                        if (RULES["portrait_cat_group_low_editorial_guard"]
                                and frame.shape[0] >= 1.5 * frame.shape[1]
                                and (len(cats) >= 2 or (cats and len(strong_subjects) >= 2))):
                            eligible_items = [item for item in eligible_items
                                              if item.get("label") == 17
                                              or item["editorial_score"] >= .5]
                        # The old output helper indexes a phantom score when the branch
                        # says recommend but the detector returned zero candidates.
                        model_decision, selected = model_output(net, data) if items else ("uncertain", [])
                        raw_model_selected_ids = [item["id"] for item in selected]
                        eligible_ids = {item["id"] for item in eligible_items}
                        selected = [item for item in selected if item["id"] in eligible_ids]
                        # When several clear object detections score highly, an
                        # uncertain scene-level branch must not hide them all.
                        # Limit the visible choice to the five strongest subjects.
                        if model_decision in ("uncertain", "out_of_scope"):
                            prominent = [item for item in eligible_items
                                         if item["source"] == "fasterrcnn"
                                         and item["score"] >= .8
                                         and item["editorial_score"] >= .8]
                            if prominent:
                                selected = sorted(prominent,
                                                  key=lambda item: (box_area(item["box"]), item["editorial_score"]),
                                                  reverse=True)[:RULES["max_independent_recommendations"]]
                        if (RULES["animal_only_startup_rescue"] and frame_index == 0
                                and len(eligible_items) == 1 and not selected):
                            only = eligible_items[0]
                            if (only["source"] == "fasterrcnn" and only.get("label") in range(16, 26)
                                    and only["score"] >= .9
                                    and box_area(only["box"]) >= .03 * frame.shape[0] * frame.shape[1]):
                                selected = [only]
                        # A crowded background can have many proposals while only
                        # a few are plausible editorial subjects. Use the score
                        # separation, not the raw proposal count, to reconsider
                        # a branch-level out-of-scope veto.
                        allow_initial_group = False
                        if RULES["sparse_branch_override"] and model_decision == "out_of_scope" and len(items) >= 5:
                            ranked = sorted(items, key=lambda z: -z["editorial_score"])
                            plausible = [z for z in ranked if z["editorial_score"] >= 0.5]
                            if (1 <= len(plausible) <= RULES["max_independent_recommendations"]
                                    and len(plausible) <= 0.4 * len(items)
                                    and len(plausible) < len(ranked)
                                    and ranked[len(plausible)]["editorial_score"] <= 0.25):
                                selected = plausible
                                allow_initial_group = True
                        split_items = [item for item in items if item["source"] == "tile_split_detector"
                                       and item["score"] >= 0.5]
                        if (model_decision == "recommend" and len(split_items) == 2
                                and all(box_area(item["box"]) > max(
                                    (box_area(old["box"]) for old in selected), default=0.0)
                                        for item in split_items)):
                            selected = split_items + selected
                        # A strong class-agnostic static proposal can be
                        # accompanied by a weak unrelated edge detection.
                        # The relative-size check applies only to new starts;
                        # existing online tracks continue through association.
                        rescued = [item for item in items if item["source"].startswith("rpn_")
                                   and item["editorial_score"] >= 0.7]
                        if rescued:
                            anchor = max(rescued, key=lambda item: item["editorial_score"])
                            selected = [item for item in selected if item is anchor or not (
                                item["source"] == "fasterrcnn" and item["score"] < 0.5
                                and item["editorial_score"] <= anchor["editorial_score"] - 0.15
                                and box_area(item["box"]) < 0.25 * box_area(anchor["box"]))]
                        # Initial recommendations should not be monopolized by
                        # clipped foreground props or tiny distant fragments
                        # when a complete, confident central proposal exists.
                        if (RULES["fragmentary_start_guard"] and model_decision == "out_of_scope"
                                and not foreground_started and len(items) >= 5):
                            high = [item for item in items if item["editorial_score"] >= 0.5]
                            max_area = max((box_area(item["box"]) for item in items), default=0.0)
                            def fragmentary(item):
                                x1,y1,x2,y2=item["box"]
                                return (x1 <= .01*frame.shape[1] or y1 <= .01*frame.shape[0]
                                        or x2 >= .99*frame.shape[1] or y2 >= .99*frame.shape[0]
                                        or box_area(item["box"]) < .1*max_area)
                            central = [item for item in items if item["source"] == "fasterrcnn"
                                       and item["score"] >= .8 and not fragmentary(item)
                                       and abs((item["box"][0]+item["box"][2])/2/frame.shape[1]-.5) <= .3
                                       and abs((item["box"][1]+item["box"][3])/2/frame.shape[0]-.5) <= .3]
                            if 1 <= len(high) <= 2 and all(fragmentary(item) for item in high) and central:
                                selected = [max(central,key=lambda item:item["score"])]
                                allow_initial_group = False
                        # If current-frame segmentation connects adjacent
                        # detected parts into a tall subject, choose the whole
                        # region rather than its contained parts.
                        whole = next((item for item in eligible_items if item["source"] == "paired_part_grabcut"), None)
                        if whole is not None:
                            selected = [whole] + [item for item in selected
                                                  if not duplicate_subject(item["box"], whole["box"])]
                        selected = [item for item in selected if item["id"] not in ui_rejected]
                        mask_options = [item for item in eligible_items if item["source"] == "maskrcnn"
                                        and item["score"] >= .65]
                        animal_masks = [item for item in mask_options
                                        if item.get("label") in range(16, 26)]
                        if len(animal_masks) >= 2:
                            # In a visible animal group, a low-editorial-score
                            # chair or container mask over an animal's legs is
                            # not another selectable subject. A distant low
                            # score prop is also excluded in larger groups.
                            mask_options = [item for item in mask_options
                                            if item.get("label") in range(16, 26)
                                            or item["editorial_score"] >= .5
                                            or (len(animal_masks) < 3 and not any(
                                                box_coverage(item["box"], animal["box"]) >= .6
                                                for animal in animal_masks))]
                        if len(mask_options) >= 2 or (frame.shape[0] >= 1.5 * frame.shape[1]
                                                       and len(mask_options) == 1
                                                       and mask_options[0]["score"] >= .9):
                            selected = mask_options + [item for item in selected
                                                       if item["source"] != "maskrcnn"]
                            # After earlier abstention, the first accepted mask
                            # must not make its independently segmented peers
                            # wait for area growth within this same checkpoint.
                            if (RULES["mask_simultaneous_start"] and not foreground_started
                                    and len(mask_options) >= 2):
                                allow_initial_group = True
                        selected = object_peers_for_choice(eligible_items, selected, frame)
                        face_options = [item for item in eligible_items if item["source"] == "yunet_face"
                                        and item["face_rescue"]]
                        if face_options:
                            selected = face_options + [item for item in selected
                                                       if not any(duplicate_subject(item["box"], face["box"])
                                                                  for face in face_options)]
                        for extra in eligible_items:
                            if (extra["source"] in ("cat_part_whole", "color_whole_object")
                                    and extra["id"] not in {chosen["id"] for chosen in selected}):
                                selected.append(extra)
                        if social_ui_seen:
                            eligible_ids = {item["id"] for item in eligible_items}
                            selected = [item for item in selected if item["id"] in eligible_ids]
                            rescue = [item for item in eligible_items
                                      if item["source"] in ("tiled_fasterrcnn_cat", "tiled_maskrcnn_cat",
                                                            "cat_template")]
                            if rescue:
                                selected = rescue + [item for item in selected
                                                     if not any(duplicate_subject(item["box"], cat["box"])
                                                                for cat in rescue)]
                                allow_initial_group = True
                    selected_ids = [item["id"] for item in selected]
                    hidden_ids, retired_ids = [], []
                    if selected and not foreground_started and abstain_checkpoints >= RULES["late_start_abstain_checkpoints"]:
                        cautious_startup = True
                    startup_rejected, new_track_ids, next_start_probes = [], [], []
                    associations, used = associate(tracks, eligible_items if not near_black else [], frame, data)
                    matched_ids = set(associations)
                    for track in tracks:
                        if not track["alive"]:
                            continue
                        if track["id"] in matched_ids:
                            cid = associations[track["id"]][0]
                            item = next(item for item in items if item["id"] == cid)
                            if track["miss_streak"] or not track.get("tracker_ok", True):
                                box = item["box"]
                                try:
                                    tracker, seed, offset = start_mil_tracker(frame,box,item["source"])
                                    track["tracker"] = tracker
                                    track["tracker_seed_box"] = seed
                                    track["tracker_offset"] = offset
                                    track["tracker_ok"] = True
                                except Exception as exc:
                                    # The candidate is still available in this
                                    # checkpoint; a failed MIL reinitialization
                                    # must not erase the entire checkpoint row.
                                    track["tracker_ok"] = False
                                    init_errors.append(f"{track['id']} reinit: {type(exc).__name__}: {exc}")
                                    log(f"TRACK_REINIT_ERROR frame={frame_index} track={track['id']} "
                                        f"{type(exc).__name__}: {exc}")
                            track["box"] = item["box"]
                            track["last_verified_box"] = item["box"]
                            track["signature"] = patch_signature(frame, item["box"])
                            track["visual_signature"] = data["features"][int(cid)-1][0].clone()
                            if item.get("label") is not None and item["score"] >= .5:
                                track["label"] = item["label"]
                                track["label_score"] = item["score"]
                            track["miss_streak"] = 0
                        else:
                            track["miss_streak"] += 1
                            if track["miss_streak"] > RULES["dormant_max_missing_checkpoints"]:
                                track["alive"] = False
                                retired_ids.append(track["id"] + ":unmatched")
                            else:
                                hidden_ids.append(track["id"])
                    candidate_track = {candidate_id: track_id for track_id, (candidate_id, _) in associations.items()}
                    online_pairs = [(item["id"], candidate_track[item["id"]], item["box"])
                                    for item in eligible_items if item["id"] in candidate_track]
                    # Merge near-identical candidate boxes before consuming track slots.
                    foreground_started_at_checkpoint = foreground_started
                    selected_order = sorted(selected, key=lambda z: (
                        0 if z["source"] == "maskrcnn" else 1,
                        -z["score"] if z["source"] == "maskrcnn" else
                        (-z["editorial_score"] if cautious_startup else -box_area(z["box"]))))
                    for item in selected_order:
                        if item["id"] in used or any(online_duplicate(item, next(z for z in items if z["id"] == p[0]), data)
                                                     for p in online_pairs):
                            continue
                        if len(online_pairs) >= RULES["max_independent_recommendations"]:
                            break
                        if (RULES["fragmentary_start_guard"] and model_decision == "out_of_scope"
                                and item["source"] == "fasterrcnn"):
                            x1,y1,x2,y2=item["box"]
                            largest=max((box_area(other["box"]) for other in items),default=0.0)
                            clipped=(x1<=.01*frame.shape[1] or y1<=.01*frame.shape[0]
                                     or x2>=.99*frame.shape[1] or y2>=.99*frame.shape[0])
                            fragment=clipped or box_area(item["box"])<.1*largest
                            matched_anchor=any(
                                candidate["source"]=="fasterrcnn" and candidate["score"]>=.8
                                and (clipped or item["score"]<=.9*candidate["score"])
                                and abs((candidate["box"][0]+candidate["box"][2])/2/frame.shape[1]-.5)<=.3
                                and abs((candidate["box"][1]+candidate["box"][3])/2/frame.shape[0]-.5)<=.3
                                and any(tid in matched_ids and (
                                    overlap(candidate["box"],existing_box)>=.1 or
                                    math.hypot(
                                        (candidate["box"][0]+candidate["box"][2]
                                         -existing_box[0]-existing_box[2])/2,
                                        (candidate["box"][1]+candidate["box"][3]
                                         -existing_box[1]-existing_box[3])/2)
                                    <= .1*math.hypot(frame.shape[1],frame.shape[0]))
                                    for _,tid,existing_box in online_pairs)
                                for candidate in items)
                            if fragment and matched_anchor:
                                startup_rejected.append(item["id"])
                                continue
                        area = box_area(item["box"])
                        prior_probe = prior_start_probe(item, prior_start_probes, frame.shape[1], frame.shape[0]) if cautious_startup else None
                        baseline_area = prior_probe["baseline_area"] if prior_probe else area
                        probe_age = prior_probe["age"] + 1 if prior_probe else 1
                        if (item["source"].startswith("rpn_")
                                and (foreground_started_at_checkpoint or cautious_startup)):
                            startup_rejected.append(item["id"])
                            continue
                        if cautious_startup and (foreground_started_at_checkpoint or
                                                 (foreground_started and not allow_initial_group)):
                            permitted = (probe_age >= 2 and
                                         area >= RULES["late_start_probe_growth_ratio"] * baseline_area and
                                         area >= RULES["late_start_relative_peak_ratio"] * peak_admitted_area)
                            # A strong, separately segmented entrant need not
                            # grow relative to the first admitted subject. Do
                            # not duplicate a dormant same-looking identity.
                            if (RULES["mask_late_independent_start"]
                                    and item["source"] == "maskrcnn" and item["score"] >= .8
                                    and area >= .012 * frame.shape[0] * frame.shape[1]):
                                signature = patch_signature(frame, item["box"])
                                dormant_duplicate = any(
                                    track["alive"] and track["miss_streak"] >= 1
                                    and track.get("label") == item.get("label")
                                    and overlap(track["last_verified_box"], item["box"]) >= .1
                                    and signature is not None and track.get("signature") is not None
                                    and float(np.dot(track["signature"], signature)) >= .8
                                    for track in tracks)
                                permitted = permitted or not dormant_duplicate
                            if not permitted:
                                startup_rejected.append(item["id"])
                                next_start_probes.append({"box": item["box"], "baseline_area": baseline_area,
                                                          "age": probe_age})
                                continue
                        box = item["box"]
                        try:
                            tracker, seed, offset = start_mil_tracker(frame,box,item["source"])
                            tid = f"T{next_id:03d}"
                            tracks.append({"id": tid, "tracker": tracker, "box": box, "alive": True,
                                           "tracker_seed_box": seed, "tracker_offset": offset,
                                           "new_candidate_id": None, "last_verified_box": box,
                                           "signature": patch_signature(frame, box), "miss_streak": 0,
                                           "visual_signature": data["features"][int(item["id"])-1][0].clone(),
                                           "label": item.get("label"), "label_score": item["score"],
                                           "origin_source": item["source"],
                                           "anchor_box": box,
                                           "tracker_ok": True})
                            candidate_track[item["id"]] = tid
                            online_pairs.append((item["id"], tid, box))
                            new_track_ids.append(tid)
                            foreground_started = True
                            next_id += 1
                        except Exception as exc:
                            init_errors.append(f"#{item['id']} {type(exc).__name__}: {exc}")
                    prior_start_probes = next_start_probes
                    # Use the more complete candidate box for the same tracked subject.
                    canonical_pairs = []
                    for cid, tid, box in online_pairs:
                        identity_track = next(track for track in tracks if track["id"] == tid)
                        allowed_items = [item for item in eligible_items
                                         if (identity_track.get("origin_source") == "cat_part_whole") ==
                                            (item["source"] == "cat_part_whole")
                                         and (identity_track.get("origin_source") == "color_whole_object") ==
                                             (item["source"] == "color_whole_object")
                                         and not identity_conflict(identity_track, item, data)
                                         and not (identity_track.get("label") == item.get("label") == 1
                                                  and item["id"] != cid
                                                  and float(torch.dot(identity_track["visual_signature"],
                                                                      data["features"][int(item["id"])-1][0])) < .72)]
                        original_item = next(item for item in items if item["id"] == cid)
                        best = (original_item if original_item["source"] in
                                ("maskrcnn", "yunet_face", "cat_part_whole", "color_whole_object")
                                else canonical_candidate(box, allowed_items))
                        candidate_track[best["id"]] = tid
                        canonical_pairs.append((best["id"], tid, best["box"]))
                        for track in tracks:
                            if track["id"] == tid:
                                track["box"] = best["box"]
                                track["last_verified_box"] = best["box"]
                                track["signature"] = patch_signature(frame, best["box"])
                                track["visual_signature"] = data["features"][int(best["id"])-1][0].clone()
                                if track.get("tracker_offset") is not None:
                                    sx,sy,sw,sh = track["tracker_seed_box"]
                                    x1,y1,x2,y2 = best["box"]
                                    track["tracker_offset"] = (x1-sx,y1-sy,x2-(sx+sw),y2-(sy+sh))
                                if best.get("label") is not None and best["score"] >= .5:
                                    track["label"] = best["label"]
                                    track["label_score"] = best["score"]
                    online_pairs = canonical_pairs
                    if RULES["crowded_animal_partial_start_hide"]:
                        animal_peers = [item for item in eligible_items
                                        if item["source"] == "maskrcnn"
                                        and item.get("label") in range(16, 26)]
                        if len(animal_peers) >= 3:
                            quality_kept = []
                            for cid, tid, box in online_pairs:
                                item = next(z for z in eligible_items if z["id"] == cid)
                                width, height = box[2] - box[0], box[3] - box[1]
                                partial_new_animal = (
                                    tid in new_track_ids and item["source"] == "maskrcnn"
                                    and item.get("label") in range(16, 26)
                                    and item["score"] < .8 and height > 0
                                    and width < 1.2 * height
                                    and any(other is not item and other.get("label") == item.get("label")
                                            and box_coverage(box, other["box"]) >= .2
                                            for other in animal_peers))
                                if partial_new_animal:
                                    # Keep its initialized identity available for
                                    # the next checkpoint, but do not present a
                                    # fragment as a usable text anchor yet.
                                    hidden_ids.append(tid)
                                    log(f"QUALITY_HOLD frame={frame_index} track={tid} candidate={cid}"
                                        " reason=partial_new_animal")
                                else:
                                    quality_kept.append((cid, tid, box))
                            online_pairs = quality_kept
                    # For overlapping recommendations, keep a single box and track.
                    deduped = []
                    for pair in sorted(online_pairs, key=lambda p: int(p[1][1:])):
                        if any(online_duplicate(next(z for z in items if z["id"] == pair[0]),
                                                next(z for z in items if z["id"] == kept[0]), data)
                               for kept in deduped):
                            retired_ids.append(pair[1] + ":duplicate_subject")
                            for track in tracks:
                                if track["id"] == pair[1]:
                                    track["alive"] = False
                            continue
                        deduped.append(pair)
                    online_ids = [pair[0] for pair in deduped[:RULES["max_independent_recommendations"]]]
                    online_tracks = [pair[1] for pair in deduped[:RULES["max_independent_recommendations"]]]
                    for pair in deduped:
                        peak_admitted_area = max(peak_admitted_area, box_area(pair[2]))
                    carry_ids = []
                    for track in tracks:
                        if (track["alive"] and track["id"] not in online_tracks
                                and track["miss_streak"] == 1 and track.get("tracker_ok", True) and not near_black
                                and reliable_box(track, frame)
                                and appearance(track, frame) >= RULES["carry_appearance_min"]
                                and len(online_tracks) + len(carry_ids) < RULES["max_independent_recommendations"]
                                and not any(overlap(track["box"], pair[2]) >= RULES["carry_visible_conflict_iou"]
                                            for pair in deduped)):
                            competing_identity = any(
                                (overlap(track["box"], item["box"]) >= .1 or
                                 overlap(track["last_verified_box"], item["box"]) >= .1)
                                and identity_conflict(track, item, data) for item in items)
                            if (not competing_identity and
                                    measured("roi_carry", visual_carry_similarity, detector, weights, frame, track,
                                             cached=cached_features)
                                    >= RULES["carry_visual_similarity_min"]):
                                carry_ids.append(track["id"])
                    hidden_ids = [tid for tid in hidden_ids if tid not in carry_ids]
                    if online_ids or carry_ids:
                        decision, decision_reason = "recommend", "online_subject_visible"
                    elif cautious_startup and startup_rejected:
                        decision, decision_reason = "none", "late_start_evidence_insufficient"
                    else:
                        decision = "uncertain" if model_decision == "recommend" else model_decision
                        decision_reason = "no_visible_online_subject"
                    if not foreground_started and items and not online_ids and not carry_ids:
                        abstain_checkpoints += 1
                    preview_name = f"f{frame_index:06d}.jpg"
                    preview_file = f"previews/{preview_name}" if draw_preview(
                        frame, items, tracks, set(online_ids), set(online_tracks + carry_ids),
                        time_s, decision, output_dir / "previews" / preview_name
                    ) else ""
                    branch = dict(zip(checkpoint.get("branch_labels", BRANCH_LABELS), [round(s, 6) for s in branch_scores]))
                    track_rows = [{"track_id": track["id"], "box_xyxy": [round(float(v), 1) for v in track["box"]],
                                   "visible": track["id"] in online_tracks or track["id"] in carry_ids,
                                   "last_detector_label": track.get("label"),
                                   "matched_candidate_id": associations.get(track["id"], (None,))[0],
                                   "match_iou": round(associations[track["id"]][1], 3) if track["id"] in associations else None}
                                  for track in tracks if track["alive"]]
                    row = {
                        "time_s": f"{time_s:.3f}", "frame_index": frame_index, "read_status": "ok",
                        "decision": decision, "model_decision": model_decision,
                        "model_selected_candidate_ids": ";".join(raw_model_selected_ids),
                        "policy_selected_candidate_ids": ";".join(selected_ids),
                        "online_recommended_candidate_ids": ";".join(online_ids),
                        "online_track_ids": ";".join(online_tracks),
                        "online_carry_track_ids": ";".join(carry_ids),
                        "hidden_track_ids": ";".join(hidden_ids),
                        "retired_track_ids": ";".join(retired_ids),
                        "startup_mode": "cautious" if cautious_startup else "standard",
                        "startup_rejected_candidate_ids": ";".join(startup_rejected),
                        "interface_rejected_candidate_ids": ";".join(sorted(ui_rejected, key=int)),
                        "mask_candidate_ids": ";".join(mask_ids),
                        "mask_suppressed_raw_ranks": ";".join(mask_suppressed),
                        "face_candidate_ids": ";".join(face_ids),
                        "new_track_ids_at_checkpoint": ";".join(new_track_ids),
                        "decision_reason": decision_reason,
                        "active_track_ids": ";".join(track["id"] for track in tracks if track["alive"]),
                        "candidate_count": len(items),
                        "candidates_json": json.dumps([
                            {"candidate_id": item["id"], "box_xyxy": [round(float(v), 1) for v in item["box"]],
                             "source": item["source"], "proposal_score_uncalibrated": round(item["score"], 6),
                             "detector_label": item.get("label"),
                             "editorial_score_uncalibrated": round(item["editorial_score"], 6),
                             "stable_track_id": candidate_track.get(item["id"])} for item in items
                        ]),
                        "tracks_json": json.dumps(track_rows),
                        "branch_scores_uncalibrated": json.dumps(branch),
                        "near_black_source_frame": near_black,
                        "tracking_lost_ids_since_previous_checkpoint": ";".join(lost_since_checkpoint),
                        "tracker_init_errors": " | ".join(init_errors),
                        "preview_file": preview_file,
                        "is_video_end": frame_index == frame_count - 1,
                        "error": "",
                    }
                    for item in items:
                        box = item["box"]
                        candidate_writer.writerow({
                            "time_s": f"{time_s:.3f}", "frame_index": frame_index, "candidate_id": item["id"],
                            "source": item["source"], "box_x1": round(box[0], 1), "box_y1": round(box[1], 1),
                            "box_x2": round(box[2], 1), "box_y2": round(box[3], 1),
                            "proposal_score_uncalibrated": round(item["score"], 6),
                            "editorial_score_uncalibrated": round(item["editorial_score"], 6),
                            "model_selected": item["id"] in raw_model_selected_ids,
                            "policy_selected": item["id"] in selected_ids,
                            "online_recommended": item["id"] in online_ids,
                            "stable_track_id": candidate_track.get(item["id"], ""),
                            "startup_rejected": item["id"] in startup_rejected,
                            "detector_label": item.get("label", ""),
                        })
                    past.extend((time_s, item["box"]) for item in items)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    log("TRACEBACK " + traceback.format_exc().replace("\n", " | "))
                    row = dict.fromkeys(TIMELINE_FIELDS, "")
                    row.update(time_s=f"{time_s:.3f}", frame_index=frame_index, read_status="ok",
                               decision="uncertain", model_decision="uncertain", error=error,
                               near_black_source_frame=near_black, is_video_end=frame_index == frame_count - 1)
                timeline_writer.writerow(row)
                timeline_stream.flush()
                candidate_stream.flush()
                os.fsync(timeline_stream.fileno())
                lost_since_checkpoint = []
                log(f"CHECKPOINT frame={frame_index} t={time_s:.3f}s decision={row['decision']} "
                    f"online={row['online_recommended_candidate_ids']} tracks={row['online_track_ids']} "
                    f"candidates={row['candidate_count']} error={error}")
                checkpoint_elapsed = time.perf_counter() - checkpoint_started
                stage_times["checkpoint_other"] += max(0., checkpoint_elapsed - (sum(stage_times.values()) - previous_stage_sum))
    finally:
        cap.release()
    elapsed = time.perf_counter() - started
    stage_times["unattributed"] = max(0., elapsed - sum(stage_times.values()))
    (output_dir / "performance.json").write_text(json.dumps({
        "seconds": {k: round(v, 6) for k, v in stage_times.items()},
        "counts": dict(counts), "total_seconds": round(elapsed, 6), "reuse_backbone": reuse_backbone,
        "opencv_threads_requested": opencv_threads or None,
        "opencv_threads_reported": cv2.getNumThreads(),
    }, indent=2), encoding="utf-8")
    log("END")
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path, help="Any local video path (MP4, MOV, WebM, etc.)")
    parser.add_argument("--until", type=float, help="Stop at this playback time, using no later frames")
    parser.add_argument("--interval", type=float, default=1.0, help="Checkpoint spacing in seconds (default: 1)")
    parser.add_argument("--output-dir", type=Path, help="New output directory; defaults under runs/")
    parser.add_argument("--model", type=Path, help="Optional path to the SHA-verified editorial v3 candidate")
    parser.add_argument("--mask-model", type=Path, required=True,
                        help="Local official Mask R-CNN v2 COCO checkpoint")
    parser.add_argument("--face-model", type=Path, required=True,
                        help="Local official OpenCV Zoo YuNet 2023mar ONNX checkpoint")
    args = parser.parse_args()
    video = args.video.expanduser().resolve()
    safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", video.stem)[:60] or "video"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = args.output_dir or HERE / "runs" / f"{safe_stem}_{stamp}"
    print(run(video, output.expanduser().resolve(), args.interval, args.until,
              args.model, args.mask_model.expanduser().resolve(),
              args.face_model.expanduser().resolve()), flush=True)


if __name__ == "__main__":
    main()
