"""Propagate one reviewed boat/grape seed each with OpenCV MIL.

No model is fitted and no threshold is selected from these videos. MIL is an
appearance tracker, so outputs are provisional and require the saved visual
review frames, especially around hands and occlusion.
"""
from __future__ import annotations

import csv
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "work/day9_trajectory_review"
SOURCES = {
    "4439948": {"file": "4439948-hd_1080_1920_30fps.mp4", "start_s": 1,
                "track_id": "boat_4439948_01", "candidate_id": 1,
                "box": (125.6, 635.2, 225.8, 666.9),
                "review": (4, (467.7, 635.9, 495.0, 649.8))},
    "6945213": {"file": "6945213-hd_1080_1920_30fps.mp4", "start_s": 2,
                "track_id": "grapes_6945213_01", "candidate_id": 2,
                "box": (313.5, 496.9, 473.1, 674.7),
                "review": (8, (345.6, 442.3, 436.7, 596.7))},
}
SOURCE_DIR = ROOT
SAMPLE_HZ = 5


def scaled_frame(frame):
    h, w = frame.shape[:2]
    scale = min(1., 960 / max(h, w))
    if scale < 1:
        frame = cv2.resize(frame, (round(w*scale), round(h*scale)))
    return frame


def inside(box, w, h):
    x, y, bw, bh = box
    cx, cy = x+bw/2, y+bh/2
    return 0 <= cx < w and 0 <= cy < h and bw > 1 and bh > 1


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for video_id, cfg in SOURCES.items():
        path = SOURCE_DIR / cfg["file"]
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise FileNotFoundError(path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps
        anchor_i = round(cfg["start_s"] * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, anchor_i)
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"Could not read {video_id} anchor")
        frame = scaled_frame(frame)
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = cfg["box"]
        seed = tuple(int(round(v)) for v in (x1, y1, x2-x1, y2-y1))
        tracker = cv2.TrackerMIL_create()
        tracker.init(frame, seed)
        review_i = round(cfg["review"][0] * fps)
        sample_every = max(1, round(fps / SAMPLE_HZ))
        lost = False
        frame_i = anchor_i
        while frame_i < frame_count:
            if frame_i == anchor_i:
                tracked = seed
                ok = True
            else:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = scaled_frame(frame)
                ok, tracked = tracker.update(frame)
            timestamp = frame_i / fps
            visible = bool(ok and inside(tracked, w, h))
            if not visible:
                lost = True
            if frame_i == anchor_i or frame_i % sample_every == 0 or frame_i == frame_count-1:
                if visible:
                    bx, by, bw, bh = map(float, tracked)
                    box_xyxy = (bx, by, bx+bw, by+bh)
                    cx, cy = bx+bw/2, by+bh/2
                else:
                    box_xyxy = (None, None, None, None)
                    cx = cy = None
                # A tracker's temporary failure is not treated as an exit.
                # Recommendation stays active through video end unless the
                # tracked center actually leaves the image.
                exited = bool(ok and not inside(tracked, w, h))
                rec = "stopped_out_of_frame" if exited else (
                    "recommended_tracking_lost" if not visible else "recommended")
                rows.append({"video_id": video_id, "time_s": f"{timestamp:.3f}",
                    "frame_index": frame_i, "seed_candidate_id": cfg["candidate_id"],
                    "initialized_here": int(frame_i == anchor_i),
                    "track_id": cfg["track_id"], "x1": box_xyxy[0], "y1": box_xyxy[1],
                    "x2": box_xyxy[2], "y2": box_xyxy[3], "center_x": cx, "center_y": cy,
                    "tracker_update_ok": int(bool(ok)), "recommendation_status": rec,
                    "stop_reason": "out_of_frame" if exited else ("video_end" if frame_i >= frame_count-1 else "")})
                if frame_i % round(fps) == 0 or frame_i == anchor_i:
                    preview = frame.copy()
                    if visible:
                        x, y, bw, bh = map(round, tracked)
                        cv2.rectangle(preview, (x,y), (x+bw,y+bh), (0,220,255), 3)
                    if frame_i == review_i:
                        rx1, ry1, rx2, ry2 = map(round, cfg["review"][1])
                        cv2.rectangle(preview, (rx1,ry1), (rx2,ry2), (255,80,40), 2)
                    cv2.putText(preview, f"{cfg['track_id']}  {timestamp:.1f}s  {rec}",
                        (12, 32), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,0,0), 4)
                    cv2.putText(preview, f"{cfg['track_id']}  {timestamp:.1f}s  {rec}",
                        (12, 32), cv2.FONT_HERSHEY_SIMPLEX, .7, (255,255,255), 1)
                    cv2.imwrite(str(OUT/f"{video_id}_{frame_i:05d}.jpg"), preview)
            frame_i += 1
        # End-of-video point: stop only at the actual video boundary.
        last = rows[-1]
        if last["video_id"] == video_id:
            last["recommendation_status"] = "stopped_video_end"
            last["stop_reason"] = "video_end"
        print(f"{video_id}: duration={duration:.2f}s anchor={cfg['start_s']}s "
              f"frames={sum(r['video_id']==video_id for r in rows)} tracker_lost={lost}")
        cap.release()
    fields = list(rows[0])
    with (OUT/"trajectory.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    print("trajectory:", OUT/"trajectory.csv")
    print("preview frames:", OUT)


if __name__ == "__main__":
    main()
