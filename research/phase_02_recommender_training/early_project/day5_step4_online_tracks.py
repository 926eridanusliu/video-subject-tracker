"""Link one-second detector boxes into provisional tracks for human review.

Run: .venv/bin/python day5_step4_online_tracks.py
This is a geometric heuristic, not ground-truth identity tracking. Every track
keeps its source video and frame IDs, so uncertain links can be corrected.
"""

import csv
from collections import Counter, defaultdict
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parent
DIR = ROOT / "work" / "day5_online"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def iou(a, b):
    x1, y1 = max(float(a["x1"]), float(b["x1"])), max(float(a["y1"]), float(b["y1"]))
    x2, y2 = min(float(a["x2"]), float(b["x2"])), min(float(a["y2"]), float(b["y2"]))
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    def area(r):
        return max(0, float(r["x2"]) - float(r["x1"])) * max(0, float(r["y2"]) - float(r["y1"]))
    union = area(a) + area(b) - intersection
    return intersection / union if union else 0.0


def dimensions(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    size = (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return size


def main():
    detections = read_csv(DIR / "sampled_detections.csv")
    by_video_time = defaultdict(list)
    for row in detections:
        by_video_time[(row["video_id"], int(row["time_s"]))].append(row)

    # The detector may call one cat a dog/person, or one cup both cup/bowl.
    # Collapse near-identical same-frame boxes before linking; keep the best score.
    for frame_key, rows in by_video_time.items():
        kept = []
        for row in sorted(rows, key=lambda r: -float(r["score"])):
            if all(iou(row, old) < .8 for old in kept):
                kept.append(row)
        by_video_time[frame_key] = kept

    tracks = []
    for video_id in sorted({r["video_id"] for r in detections}, key=int):
        video_tracks = []
        times = sorted(t for v, t in by_video_time if v == video_id)
        for time in times:
            rows = by_video_time[(video_id, time)]
            pairs = []
            for j, row in enumerate(rows):
                for i, track in enumerate(video_tracks):
                    previous = track[-1]
                    if int(previous["time_s"]) != time - 1:
                        continue
                    overlap = iou(previous, row)
                    if overlap >= .25:
                        pairs.append((overlap, i, j))
            used_tracks, used_rows = set(), set()
            for _, i, j in sorted(pairs, reverse=True):
                if i not in used_tracks and j not in used_rows:
                    video_tracks[i].append(rows[j])
                    used_tracks.add(i)
                    used_rows.add(j)
            for j, row in enumerate(rows):
                if j not in used_rows:
                    video_tracks.append([row])
        for index, items in enumerate(video_tracks, 1):
            tracks.append((f"V{int(video_id)}_T{index:03d}", items))

    size_cache = {}
    output = []
    for track_id, items in tracks:
        rep = max(items, key=lambda r: float(r["score"]))
        video_file = rep["video_file"]
        if video_file not in size_cache:
            size_cache[video_file] = dimensions(video_file)
        width, height = size_cache[video_file]
        area = lambda r: max(0, float(r["x2"]) - float(r["x1"])) * max(0, float(r["y2"]) - float(r["y1"]))
        output.append({
            "track_id": track_id, "video_id": rep["video_id"], "video_file": video_file,
            "detector_class": rep["class_name"],
            "first_s": items[0]["time_s"], "last_s": items[-1]["time_s"],
            "sampled_hits": len(items), "mean_score": f"{sum(float(r['score']) for r in items) / len(items):.3f}",
            "max_frame_area_fraction": f"{max(area(r) / (width * height) for r in items):.4f}",
            "representative_s": rep["time_s"], "representative_number": rep["candidate_in_frame"],
            "representative_preview": str(DIR / rep["preview_file"]),
            "observations": " ".join(f"{r['time_s']}s#{r['candidate_in_frame']}" for r in items),
        })
    path = DIR / "provisional_tracks.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    for video_id in range(1, 7):
        group = [r for r in output if int(r["video_id"]) == video_id]
        print(f"V{video_id}: {len(group)} provisional tracks; length distribution {dict(Counter(int(r['sampled_hits']) for r in group))}")
        for row in sorted(group, key=lambda r: -int(r["sampled_hits"]))[:5]:
            print(f"  {row['track_id']} {row['detector_class']} {row['first_s']}–{row['last_s']}s, "
                  f"{row['sampled_hits']} hits, max area {row['max_frame_area_fraction']}")
    print(path)


if __name__ == "__main__":
    main()
