"""Day 10 basic editorial recommender. Causal, checkpointed local-video CLI.

Run from the project root:
  .venv/bin/python work/day10_recommender/recommend_video.py VIDEO.mp4
  .venv/bin/python work/day10_recommender/recommend_video.py VIDEO.mp4 --until 5.2

The v1 editorial weights are frozen. This wraps the reviewed day 9 proposal,
scoring and online tracking flow. No reviewed IDs, boxes or future frames enter
inference. Scores are uncalibrated and the purple proposal is experimental.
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
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
ROOT = WORK.parent
sys.path.insert(0, str(ROOT))
from day6_visual_features import encode_frame
from day8_pretrained_ranker import candidate_geometry
from day9_editorial_train import EditorialNet
from day9_editorial_online import output as model_output, overlap

MODEL_SHA256 = "5cc9150bff7c14f4edf661bc48695f6e2a6ce0e6dbcb145d5dee3d4d0d48ba22"
BRANCH_LABELS = ["recommend", "none", "invalid_candidate", "out_of_scope"]
RULES = {
    "frame_max_side": 960,
    "detector_score_min": 0.25,
    "candidate_cap": 8,
    "duplicate_iou": 0.8,
    "frame_area_max": 0.6,
    "online_match_iou_min": 0.05,
    "max_independent_recommendations": 5,
    "near_black_fraction_min": 0.99,
    "tracker": "OpenCV TrackerMIL",
    "purple_component_experimental": True,
}
TIMELINE_FIELDS = [
    "time_s", "frame_index", "read_status", "decision", "model_decision",
    "model_selected_candidate_ids", "online_recommended_candidate_ids",
    "online_track_ids", "active_track_ids", "candidate_count", "candidates_json",
    "tracks_json", "branch_scores_uncalibrated", "near_black_source_frame",
    "tracking_lost_ids_since_previous_checkpoint", "tracker_init_errors",
    "preview_file", "is_video_end", "error",
]
CANDIDATE_FIELDS = [
    "time_s", "frame_index", "candidate_id", "source", "box_x1", "box_y1",
    "box_x2", "box_y2", "proposal_score_uncalibrated",
    "editorial_score_uncalibrated", "model_selected", "online_recommended",
    "stable_track_id",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_path(explicit: Path | None) -> Path:
    paths = [explicit] if explicit else sorted((WORK / "day9_editorial").rglob("editorial_v1.pt"))
    matching = [p for p in paths if p and p.is_file() and sha256(p) == MODEL_SHA256]
    if len(matching) != 1:
        raise RuntimeError(f"Expected exactly one unchanged editorial_v1.pt; found {len(matching)}. Use --model if needed.")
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


def proposals(pred, frame):
    height, width = frame.shape[:2]
    items = []
    for box, score in zip(pred["boxes"], pred["scores"]):
        if float(score) < RULES["detector_score_min"] or len(items) >= RULES["candidate_cap"]:
            break
        bounds = [float(v) for v in box.tolist()]
        area = max(0, bounds[2] - bounds[0]) * max(0, bounds[3] - bounds[1])
        if area / (width * height) > RULES["frame_area_max"]:
            continue
        if any(overlap(bounds, other["box"]) >= RULES["duplicate_iou"] for other in items):
            continue
        items.append({"box": bounds, "score": float(score), "source": "fasterrcnn"})
    for extra in purple_proposals(pred, frame):
        if len(items) >= RULES["candidate_cap"]:
            break
        if any(overlap(extra["box"], item["box"]) > 0.5 for item in items):
            continue
        items.append(extra)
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


def feature_data(detector, weights, frame, items, time_s, past):
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    width, height = image.size
    boxes = [item["box"] for item in items]
    box_rows = [dict(zip(("x1", "y1", "x2", "y2"), box)) for box in boxes]
    with torch.inference_mode():
        vectors = encode_frame(detector, weights, image, box_rows)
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


def associate(tracks, items):
    pairs = sorted(((overlap(track["box"], item["box"]), track["id"], item["id"])
                    for track in tracks if track["alive"] for item in items), reverse=True)
    mapping, used = {}, set()
    for iou, track_id, candidate_id in pairs:
        if iou < RULES["online_match_iou_min"]:
            break
        if track_id not in mapping and candidate_id not in used:
            mapping[track_id] = (candidate_id, iou)
            used.add(candidate_id)
    return mapping, used


def draw_preview(frame, items, tracks, online_ids, time_s, decision, path):
    canvas = frame.copy()
    for item in items:
        x1, y1, x2, y2 = map(round, item["box"])
        color = (0, 220, 0) if item["id"] in online_ids else (0, 155, 255)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(canvas, f"#{item['id']}", (max(0, x1), max(18, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    for track in tracks:
        if track["alive"]:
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


def run(video: Path, output_dir: Path, interval_s: float, until_s: float | None, explicit_model: Path | None):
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
    final_index = frame_count - 1 if until_s is None else min(frame_count - 1, int(math.floor(until_s * fps + 1e-8)))
    schedule = checkpoints(fps, frame_count, interval_s, final_index)
    torch.set_num_threads(4)
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
    net = EditorialNet().eval()
    net.load_state_dict(checkpoint["state_dict"])
    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    detector = fasterrcnn_mobilenet_v3_large_fpn(weights=weights).eval().cpu()
    detector.requires_grad_(False)
    version = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_video": str(video), "source_sha256": source_hash,
        "source_fps": fps, "source_frame_count": frame_count,
        "processed_through_frame": final_index, "processed_through_s": final_index / fps,
        "interval_s": interval_s, "model_path": str(weights_path),
        "editorial_v1_sha256": MODEL_SHA256,
        "entry_script_sha256": sha256(Path(__file__)),
        "rules": RULES, "torch": torch.__version__, "opencv": cv2.__version__,
        "score_note": "All detector, proposal, branch and editorial scores are uncalibrated; color_component proposal_score=0.25 is a feature placeholder.",
        "known_limits": [
            "Purple color-component proposals are experimental and designed on reviewed development videos.",
            "The current editorial model does not select the separate grape proposals in the reviewed purple-cabbage video.",
            "MIL tracks can drift or remain active without a reliable candidate match; unmatched tracks are not online recommendations.",
            "Current-frame branch decisions can differ from online continuity decisions.",
            "No v2 training or weight update occurs in this entry point.",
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
    log(f"START video={video} sha256={source_hash} fps={fps} frames={frame_count} through={final_index} checkpoints={len(schedule)}")
    try:
        with timeline_path.open("x", newline="", encoding="utf-8") as timeline_stream, \
                candidate_path.open("x", newline="", encoding="utf-8") as candidate_stream:
            timeline_writer = csv.DictWriter(timeline_stream, fieldnames=TIMELINE_FIELDS)
            candidate_writer = csv.DictWriter(candidate_stream, fieldnames=CANDIDATE_FIELDS)
            timeline_writer.writeheader()
            candidate_writer.writeheader()
            for frame_index in range(final_index + 1):
                ok, original = cap.read()
                if not ok:
                    log(f"READ_FAILURE frame={frame_index}")
                    for pending in sorted(i for i in schedule if i >= frame_index):
                        row = dict.fromkeys(TIMELINE_FIELDS, "")
                        row.update(time_s=f"{pending / fps:.3f}", frame_index=pending, read_status="failed",
                                   decision="uncertain", model_decision="uncertain",
                                   error=f"frame {frame_index} unreadable", is_video_end=pending == frame_count - 1)
                        timeline_writer.writerow(row)
                    break
                frame = resize(original)
                near_black = float((frame.max(axis=2) < 8).mean()) > RULES["near_black_fraction_min"]
                if near_black:
                    for track in tracks:
                        if track["alive"]:
                            track["alive"] = False
                            lost_since_checkpoint.append(track["id"] + ":black_frame")
                if frame_index:
                    for track in tracks:
                        if track["alive"]:
                            try:
                                good, box = track["tracker"].update(frame)
                            except Exception as exc:
                                good, box = False, None
                                log(f"TRACK_UPDATE_ERROR frame={frame_index} track={track['id']} {type(exc).__name__}: {exc}")
                            track["alive"] = bool(good)
                            if good:
                                track["box"] = (box[0], box[1], box[0] + box[2], box[1] + box[3])
                            else:
                                lost_since_checkpoint.append(track["id"] + ":tracker_lost")
                if frame_index not in schedule:
                    continue
                time_s = frame_index / fps
                error = ""
                init_errors = []
                try:
                    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    with torch.inference_mode():
                        pred = detector([weights.transforms()(image)])[0]
                    items = proposals(pred, frame)
                    data = feature_data(detector, weights, frame, items, time_s, past)
                    scores, branch_scores = model_scores(net, data)
                    for item, score in zip(items, scores):
                        item["editorial_score"] = float(score)
                    model_decision, selected = model_output(net, data)
                    selected_ids = [item["id"] for item in selected]
                    associations, used = associate(tracks, items)
                    for item in selected:
                        if item["id"] in used:
                            continue
                        if sum(track["alive"] for track in tracks) >= RULES["max_independent_recommendations"]:
                            break
                        box = item["box"]
                        seed = tuple(round(v) for v in (box[0], box[1], box[2] - box[0], box[3] - box[1]))
                        try:
                            if seed[2] <= 0 or seed[3] <= 0:
                                raise ValueError(f"invalid seed {seed}")
                            tracker = cv2.TrackerMIL_create()
                            tracker.init(frame, seed)
                            tracks.append({"id": f"T{next_id:03d}", "tracker": tracker, "box": box, "alive": True,
                                           "new_candidate_id": item["id"]})
                            next_id += 1
                        except Exception as exc:
                            init_errors.append(f"#{item['id']} {type(exc).__name__}: {exc}")
                    candidate_track = {candidate_id: track_id for track_id, (candidate_id, _) in associations.items()}
                    for track in tracks:
                        if track["alive"] and track.get("new_candidate_id"):
                            candidate_track[track["new_candidate_id"]] = track["id"]
                            track["new_candidate_id"] = None
                    online_ids = [item["id"] for item in items if item["id"] in candidate_track]
                    online_ids = online_ids[:RULES["max_independent_recommendations"]]
                    online_tracks = [candidate_track[cid] for cid in online_ids]
                    decision = "recommend" if online_ids else ("uncertain" if model_decision == "recommend" else model_decision)
                    preview_name = f"f{frame_index:06d}.jpg"
                    preview_file = f"previews/{preview_name}" if draw_preview(
                        frame, items, tracks, set(online_ids), time_s, decision, output_dir / "previews" / preview_name
                    ) else ""
                    branch = dict(zip(checkpoint.get("branch_labels", BRANCH_LABELS), [round(s, 6) for s in branch_scores]))
                    track_rows = [{"track_id": track["id"], "box_xyxy": [round(float(v), 1) for v in track["box"]],
                                   "matched_candidate_id": associations.get(track["id"], (None,))[0],
                                   "match_iou": round(associations[track["id"]][1], 3) if track["id"] in associations else None}
                                  for track in tracks if track["alive"]]
                    row = {
                        "time_s": f"{time_s:.3f}", "frame_index": frame_index, "read_status": "ok",
                        "decision": decision, "model_decision": model_decision,
                        "model_selected_candidate_ids": ";".join(selected_ids),
                        "online_recommended_candidate_ids": ";".join(online_ids),
                        "online_track_ids": ";".join(online_tracks),
                        "active_track_ids": ";".join(track["id"] for track in tracks if track["alive"]),
                        "candidate_count": len(items),
                        "candidates_json": json.dumps([
                            {"candidate_id": item["id"], "box_xyxy": [round(float(v), 1) for v in item["box"]],
                             "source": item["source"], "proposal_score_uncalibrated": round(item["score"], 6),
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
                            "model_selected": item["id"] in selected_ids,
                            "online_recommended": item["id"] in online_ids,
                            "stable_track_id": candidate_track.get(item["id"], ""),
                        })
                    past.extend((time_s, item["box"]) for item in items)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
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
    finally:
        cap.release()
    log("END")
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path, help="Any local video path (MP4, MOV, WebM, etc.)")
    parser.add_argument("--until", type=float, help="Stop at this playback time, using no later frames")
    parser.add_argument("--interval", type=float, default=1.0, help="Checkpoint spacing in seconds (default: 1)")
    parser.add_argument("--output-dir", type=Path, help="New output directory; defaults under day10_recommender/runs/")
    parser.add_argument("--model", type=Path, help="Optional path to the unchanged editorial_v1.pt")
    args = parser.parse_args()
    video = args.video.expanduser().resolve()
    safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", video.stem)[:60] or "video"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = args.output_dir or HERE / "runs" / f"{safe_stem}_{stamp}"
    print(run(video, output.expanduser().resolve(), args.interval, args.until, args.model), flush=True)


if __name__ == "__main__":
    main()
