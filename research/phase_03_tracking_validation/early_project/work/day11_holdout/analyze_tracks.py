"""Read-only diagnostics of sealed online IDs and selected-box overlap."""
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return intersection / (area_a + area_b - intersection) if area_a + area_b > intersection else 0


def main():
    results = {}
    for unit in (f"v{i:02d}" for i in range(1, 6)):
        with (HERE / "raw_runs" / unit / "timeline.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        ids_by_point = [set(filter(None, row["online_track_ids"].split(";"))) for row in rows]
        all_tracks = sorted(set().union(*ids_by_point))
        intervals = {}
        for track_id in all_tracks:
            spans = []
            start = None
            for i, ids in enumerate(ids_by_point):
                if track_id in ids and start is None:
                    start = i
                if track_id not in ids and start is not None:
                    spans.append([rows[start]["time_s"], rows[i-1]["time_s"]])
                    start = None
            if start is not None:
                spans.append([rows[start]["time_s"], rows[-1]["time_s"]])
            intervals[track_id] = spans
        full_turnover = []
        for i in range(1, len(rows)):
            old, new = ids_by_point[i-1], ids_by_point[i]
            if old and new and not old.intersection(new):
                full_turnover.append({"time_s": rows[i]["time_s"], "prior_track_ids": sorted(old),
                                      "current_track_ids": sorted(new)})
        overlap_events = []
        for row in rows:
            if not row["candidates_json"]:
                continue
            candidates = {item["candidate_id"]: item["box_xyxy"] for item in json.loads(row["candidates_json"])}
            selected = [x for x in row["online_recommended_candidate_ids"].split(";") if x]
            for a, b in itertools.combinations(selected, 2):
                score = iou(candidates[a], candidates[b])
                if score >= 0.5:
                    overlap_events.append({"time_s": row["time_s"], "candidate_ids": [a, b],
                                           "box_iou": round(score, 3)})
        results[unit] = {"recommended_track_intervals": intervals,
                         "track_reappearances_after_gap": [tid for tid, spans in intervals.items() if len(spans) > 1],
                         "complete_online_track_set_turnover": full_turnover,
                         "simultaneous_recommended_box_iou_at_least_0_5": overlap_events,
                         "interpretation": "These are program output diagnostics, not verified object identity or duplicate labels."}
    with (HERE / "trajectory_diagnostics.json").open("x", encoding="utf-8") as stream:
        json.dump(results, stream, ensure_ascii=False, indent=2)
    print(json.dumps({k: {"tracks": len(v["recommended_track_intervals"]),
                          "reappearing": v["track_reappearances_after_gap"],
                          "full_turnover_count": len(v["complete_online_track_set_turnover"]),
                          "selected_box_overlap_events": len(v["simultaneous_recommended_box_iou_at_least_0_5"])}
                      for k, v in results.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
