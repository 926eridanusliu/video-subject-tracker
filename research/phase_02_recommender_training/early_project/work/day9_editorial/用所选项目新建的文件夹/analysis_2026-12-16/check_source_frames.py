"""Recheck disputed checkpoint frames against the original MP4 files.

The first-pass JPEGs are derived evidence, not a substitute for source video.
This script writes only into analysis_2026-12-16 and never alters the raw run.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "first_blind_run_2026-12-14"
SCHEDULE = json.loads((OLD / "frozen_versions_and_schedule.json").read_text())
POINTS = {"5380467": [0, 96, 120, 240, 288, 309, 310, 311],
          "8487054": [0, 150, 250], "7889638": [0, 75, 175, 400]}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    for video in SCHEDULE["videos"]:
        ap.add_argument("--" + video["video_id"], type=Path, default=Path(video["path"]))
    args = ap.parse_args()
    rows = []
    for video in SCHEDULE["videos"]:
        vid = video["video_id"]
        path = getattr(args, vid)
        if not path.is_file():
            rows.append({"video_id": vid, "source_path": str(path), "status": "source_missing"})
            continue
        source_hash = digest(path)
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            rows.append({"video_id": vid, "source_path": str(path), "status": "open_failed"})
            continue
        fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for idx in POINTS[vid]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            row = {"video_id": vid, "source_path": str(path), "source_sha256": source_hash,
                   "source_matches_first_pass": source_hash == video["sha256"],
                   "fps": fps, "frame_count": count, "frame_index": idx,
                   "time_s": idx / fps if fps else None, "status": "read_ok" if ok else "read_failed"}
            if ok:
                row.update(height=frame.shape[0], width=frame.shape[1],
                           mean_bgr=float(frame.mean()),
                           fraction_near_black=float(np.mean(np.max(frame, axis=2) < 8)),
                           frame_sha256=hashlib.sha256(frame.tobytes()).hexdigest())
                scale = min(1, 960 / max(frame.shape[:2]))
                reduced = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)))
                name = f"source_{vid}_f{idx:06d}.jpg"
                cv2.imwrite(str(HERE / name), reduced)
                row["source_preview"] = name
            rows.append(row)
        cap.release()
    with (HERE / "source_frame_check.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
