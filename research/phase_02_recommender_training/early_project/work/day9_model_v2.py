"""Day 9 conservative postprocessor for the frozen day-8 saliency ranker.

This does not train on day-9 videos. It adjusts candidate scores for oversized
boxes and abstains when the top-ranked box is much larger than a compact
alternative. The scores remain ranking scores, not calibrated probabilities.
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PRIVATE = ROOT / "work/day9_private"
OUT = ROOT / "work/day9_model_v2"
BOX_PENALTY = 7.0
AREA_RATIO_ABSTAIN = 2.0


def area(row):
    x1, y1, x2, y2 = map(float, row["box_xyxy"].split())
    return max(0., x2-x1) * max(0., y2-y1)


def logit(p):
    p = min(1-1e-6, max(1e-6, p))
    return math.log(p/(1-p))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (PRIVATE/"detections.csv").open(newline="") as f:
        detections = list(csv.DictReader(f))
    with (PRIVATE/"saliency_baseline.csv").open(newline="") as f:
        baseline = list(csv.DictReader(f))
    det = {(r["case_id"], r["candidate_id"]): r for r in detections}
    groups = defaultdict(list)
    for r in baseline:
        d = det[(r["case_id"], r["candidate_id"])]
        groups[r["case_id"]].append({**r, "area": area(d),
                                     "box": d["box_xyxy"],
                                     "class_name_diagnostic": d["class_name"]})
    output = []
    decisions = {
        "4439948_1s": ("recommend", "1"), "4439948_4s": ("recommend", "1"),
        "5703372_4s": ("recommend", "3"), "5703372_22s": ("recommend", "3"),
        "6945213_2s": ("recommend", "2"), "6945213_8s": ("recommend", "2"),
        "7703997_2s": ("recommend", "1"), "7703997_8s": ("recommend", "1"),
    }
    for case, rows in sorted(groups.items()):
        max_area = max(r["area"] for r in rows)
        for r in rows:
            p = float(r["saliency_score"])
            # Frames are resized to a maximum side of 960px in the detector
            # packet; use that fixed canvas so an unrelated proposal cannot
            # change every candidate's area penalty.
            frame_area = 554 * 960 if case.startswith("5703372") else 554 * 960
            adjusted = logit(p) - BOX_PENALTY * (r["area"] / frame_area)
            r["v2_score"] = 1 / (1 + math.exp(-max(-30., min(30., adjusted))))
        ranked = sorted(rows, key=lambda r: r["v2_score"], reverse=True)
        best = ranked[0]
        compact_alt = next((r for r in ranked[1:]
                            if best["area"] >= AREA_RATIO_ABSTAIN * r["area"]
                            and r["v2_score"] >= best["v2_score"] * 0.25), None)
        status = "uncertain" if compact_alt else "ranked_candidate"
        pred_id = "" if compact_alt else best["candidate_id"]
        label, label_id = decisions[case]
        output.append({
            "case_id": case, "v2_status": status, "v2_candidate_id": pred_id,
            "v2_top_candidate_if_not_abstaining": best["candidate_id"],
            "v2_top_score": round(best["v2_score"], 4),
            "runner_up_id": ranked[1]["candidate_id"] if len(ranked)>1 else "",
            "baseline_top_id": max(rows, key=lambda r: float(r["saliency_score"]))["candidate_id"],
            "reviewed_decision": label, "reviewed_candidate_id": label_id,
            "review_source": "user-reviewed teacher advice supplied 2026-12-14",
            "top_class_diagnostic_only": best["class_name_diagnostic"],
            "area_ratio_to_frame": round(best["area"]/(554*960), 4),
        })
    fields = list(output[0])
    with (OUT/"case_results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(output)
    with (OUT/"ranked_candidates.csv").open("w", newline="") as f:
        fields = ["case_id", "candidate_id", "saliency_score", "v2_score",
                  "detector_score", "area_px", "box_xyxy", "class_name_diagnostic"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for case, rows in sorted(groups.items()):
            for r in sorted(rows, key=lambda x: x["v2_score"], reverse=True):
                w.writerow({"case_id": case, "candidate_id": r["candidate_id"],
                            "saliency_score": r["saliency_score"],
                            "v2_score": round(r["v2_score"], 4),
                            "detector_score": r["detector_score"], "area_px": round(r["area"],1),
                            "box_xyxy": r["box"], "class_name_diagnostic": r["class_name_diagnostic"]})
    print(f"Wrote {len(output)} cases to {OUT}")
    for r in output:
        print(r["case_id"], r["v2_status"], r["v2_candidate_id"] or "-",
              "baseline #"+r["baseline_top_id"], "review:",
              r["reviewed_decision"], r["reviewed_candidate_id"] or "-")


if __name__ == "__main__":
    main()
