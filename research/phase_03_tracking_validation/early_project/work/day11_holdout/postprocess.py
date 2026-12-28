"""Read sealed Day 11 first pass; write frozen-rule baseline and summaries."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE / "pre_run_manifest.json").read_text())
RULE = json.loads((HERE / "baseline_rule.json").read_text())


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def overlap(a, b):
    x = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    intersection = x * y
    return intersection / (area_a + area_b - intersection) if area_a + area_b > intersection else 0.0


def split_ids(text):
    return [x for x in text.split(";") if x]


def verify_seal():
    seal_path = HERE / "first_pass_artifact_hashes.json"
    if not seal_path.is_file():
        raise RuntimeError("Raw first-pass hash seal is missing; stop before postprocessing")
    seal = json.loads(seal_path.read_text())
    if seal["stage"] != "raw_first_pass_closed_before_baseline_or_summary":
        raise RuntimeError("Wrong seal stage")
    if seal["manifest_sha256"] != sha256(HERE / "pre_run_manifest.json"):
        raise RuntimeError("Frozen pre-run manifest changed")
    checked = 0
    for unit in seal["units"]:
        for relative, expected in unit["files"].items():
            if sha256(HERE / relative) != expected:
                raise RuntimeError(f"Raw artifact changed: {relative}")
            checked += 1
    return seal, checked


def zero_periods(rows):
    periods, start, finish = [], None, None
    for row in rows:
        zero = not split_ids(row["online_track_ids"])
        if zero:
            if start is None:
                start = row["time_s"]
            finish = row["time_s"]
        elif start is not None:
            periods.append({"from_s": start, "through_s": finish})
            start, finish = None, None
    if start is not None:
        periods.append({"from_s": start, "through_s": finish})
    return periods


def contact_sheet(video, rows):
    cols, cell_w, cell_h = 5, 250, 290
    canvas = Image.new("RGB", (cols * cell_w, ((len(rows) + cols - 1)//cols) * cell_h), "white")
    draw = ImageDraw.Draw(canvas)
    for i, row in enumerate(rows):
        x, y = (i % cols) * cell_w, (i // cols) * cell_h
        draw.text((x + 5, y + 4), f"{row['time_s']}s  {row['decision']}", fill="black")
        draw.text((x + 5, y + 23), f"online {row['online_recommended_candidate_ids'] or '-'} / {row['online_track_ids'] or '-'}", fill="black")
        path = HERE / "raw_runs" / video["unit_id"] / row["preview_file"] if row["preview_file"] else None
        if path and path.is_file():
            image = Image.open(path).convert("RGB")
            image.thumbnail((cell_w - 10, cell_h - 56))
            canvas.paste(image, (x + (cell_w - image.width)//2, y + 50))
        else:
            draw.text((x + 20, y + 120), "NO PREVIEW / ERROR", fill=(180, 0, 0))
    path = HERE / f"contact_{video['unit_id']}.jpg"
    canvas.save(path, quality=90)
    return path.name


def main():
    seal, checked = verify_seal()
    assert RULE == MANIFEST["baseline_rule"]
    assert RULE["name"] == "proposal_score_top5_nonduplicate"
    summaries = []
    all_baseline = []
    for video in MANIFEST["videos"]:
        unit_id = video["unit_id"]
        run = HERE / "raw_runs" / unit_id
        timeline = read_csv(run / "timeline.csv")
        candidates = read_csv(run / "candidates.csv")
        if [int(r["frame_index"]) for r in timeline] != video["checkpoint_frame_indices"]:
            raise RuntimeError(f"Checkpoint schedule differs from frozen manifest: {unit_id}")
        by_frame = defaultdict(list)
        for candidate in candidates:
            by_frame[int(candidate["frame_index"])].append(candidate)
        baseline_rows, baseline_candidates = [], []
        for row in timeline:
            frame_index = int(row["frame_index"])
            current = by_frame[frame_index]
            selected = []
            if row["read_status"] == "ok" and not row["error"]:
                ranked = sorted(current, key=lambda c: (-float(c["proposal_score_uncalibrated"]), int(c["candidate_id"])))
                for candidate in ranked:
                    box = [float(candidate[k]) for k in ("box_x1", "box_y1", "box_x2", "box_y2")]
                    if any(overlap(box, old_box) >= 0.8 for _, old_box in selected):
                        continue
                    selected.append((candidate["candidate_id"], box))
                    if len(selected) == 5:
                        break
                decision = "recommend" if selected else "none"
            else:
                decision = "uncertain"
            selected_ids = {candidate_id for candidate_id, _ in selected}
            baseline_rows.append({"unit_id": unit_id, "time_s": row["time_s"], "frame_index": frame_index,
                                  "read_status": row["read_status"], "decision": decision,
                                  "selected_candidate_ids": ";".join(candidate_id for candidate_id, _ in selected),
                                  "selection_count": len(selected), "candidate_count": len(current),
                                  "error": row["error"]})
            for candidate in current:
                baseline_candidates.append({"unit_id": unit_id, **candidate,
                                            "baseline_selected": candidate["candidate_id"] in selected_ids})
        baseline_dir = HERE / "baseline_runs" / unit_id
        baseline_dir.mkdir(parents=True, exist_ok=False)
        write_csv(baseline_dir / "timeline.csv", baseline_rows, list(baseline_rows[0]))
        write_csv(baseline_dir / "candidates.csv", baseline_candidates,
                  list(baseline_candidates[0]) if baseline_candidates else ["unit_id", "time_s", "frame_index", "candidate_id", "baseline_selected"])
        all_baseline.extend(baseline_rows)
        contact = contact_sheet(video, timeline)
        track_times = defaultdict(list)
        for row in timeline:
            for track_id in split_ids(row["online_track_ids"]):
                track_times[track_id].append(row["time_s"])
        first = next((r["time_s"] for r in timeline if split_ids(r["online_track_ids"])), None)
        lost = [{"time_s": r["time_s"], "events": r["tracking_lost_ids_since_previous_checkpoint"]}
                for r in timeline if r["tracking_lost_ids_since_previous_checkpoint"]]
        errors = [{"time_s": r["time_s"], "read_status": r["read_status"],
                   "error": r["error"], "tracker_init_errors": r["tracker_init_errors"]}
                  for r in timeline if r["read_status"] != "ok" or r["error"] or r["tracker_init_errors"]]
        summaries.append({"unit_id": unit_id, "filename": video["filename"], "checkpoints": len(timeline),
                          "first_online_recommend_s": first,
                          "max_simultaneous_online_recommendations": max(len(split_ids(r["online_track_ids"])) for r in timeline),
                          "final_online_track_ids": split_ids(timeline[-1]["online_track_ids"]),
                          "zero_recommendation_periods": zero_periods(timeline),
                          "decision_counts": dict(Counter(r["decision"] for r in timeline)),
                          "track_appearances": {track_id: {"first_s": times[0], "last_s": times[-1],
                                                             "checkpoints": len(times)} for track_id, times in track_times.items()},
                          "track_births_after_first": max(0, len(track_times)-len(split_ids(next((r["online_track_ids"] for r in timeline if split_ids(r["online_track_ids"])), "")))),
                          "tracking_lost_events": lost, "runtime_errors": errors,
                          "baseline_first_recommend_s": next((r["time_s"] for r in baseline_rows if r["decision"] == "recommend"), None),
                          "baseline_max_simultaneous": max(int(r["selection_count"]) for r in baseline_rows),
                          "contact_sheet": contact,
                          "interpretation_limit": "Track ID turnover is observable; object-identity switching needs human review. Candidate IDs can reorder."})
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
              "status": "first blind model pass sealed before baseline and summary; no human ground truth; no accuracy metric",
              "raw_artifact_hash_seal_sha256": sha256(HERE / "first_pass_artifact_hashes.json"),
              "raw_files_verified": checked, "baseline_rule": RULE,
              "videos": summaries}
    with (HERE / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    integrity = {"checked_at_utc": datetime.now(timezone.utc).isoformat(),
                 "raw_first_pass_files_match_seal": True,
                 "raw_files_verified": checked,
                 "pre_run_manifest_sha256": sha256(HERE / "pre_run_manifest.json"),
                 "first_pass_artifact_hashes_sha256": sha256(HERE / "first_pass_artifact_hashes.json")}
    with (HERE / "postprocess_integrity.json").open("x", encoding="utf-8") as stream:
        json.dump(integrity, stream, ensure_ascii=False, indent=2)
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
