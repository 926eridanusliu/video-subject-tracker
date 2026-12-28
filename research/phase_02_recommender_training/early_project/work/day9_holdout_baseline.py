"""Score the new videos with the frozen day-8 *saliency* ranker, without fitting.

This is a diagnostic candidate ordering, not an editorial recommendation or
an accuracy evaluation. The four videos remain completely held out.
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import torch
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)

from day9_blind_packets import CHECKPOINTS, PRIVATE, ROOT, SOURCE, frame_at

OLD_ROOT = Path("<EARLY_PROJECT_ROOT>")
sys.path.insert(0, str(OLD_ROOT))
from day6_visual_features import encode_frame  # noqa: E402
from day8_pretrained_ranker import Ranker, candidate_geometry  # noqa: E402


def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with (PRIVATE / "detections.csv").open(newline="") as h:
        groups = defaultdict(list)
        for row in csv.DictReader(h):
            groups[row["case_id"]].append(row)
    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    detector = fasterrcnn_mobilenet_v3_large_fpn(weights=weights).eval().cpu()
    detector.requires_grad_(False)
    checkpoint = torch.load(OLD_ROOT / "work/day8_davsod/pretrained_ranker/visual_ranker.pt",
                            map_location="cpu", weights_only=False)
    model = Ranker(True)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    output = []
    for filename, times in CHECKPOINTS.items():
        cap = cv2.VideoCapture(str(SOURCE / filename))
        fps = cap.get(cv2.CAP_PROP_FPS)
        try:
            for t in times:
                case_id = f"{filename.split('-')[0]}_{t}s"
                rows = groups[case_id]
                if not rows:
                    print(f"{case_id}: no detector proposals")
                    continue
                image = frame_at(cap, t, fps)
                boxes = [[float(x) for x in row["box_xyxy"].split()] for row in rows]
                candidates = [dict(zip(("x1", "y1", "x2", "y2"), box)) for box in boxes]
                with torch.inference_mode():
                    features = encode_frame(detector, weights, image, candidates)
                    for j, (row, box) in enumerate(zip(rows, boxes)):
                        score = float(row["detector_score"])
                        geom = torch.tensor([candidate_geometry(box, boxes, score,
                                                                 image.width, image.height)])
                        logit = model(features[2*j][None], features[2*j+1][None],
                                      features[-1][None], geom)
                        output.append({"case_id": case_id, "candidate_id": row["candidate_id"],
                                       "saliency_score": round(logit.sigmoid().item(), 4),
                                       "detector_score": score, "class_name_for_diagnostics": row["class_name"]})
                ranked = sorted((r for r in output if r["case_id"] == case_id),
                                key=lambda r: r["saliency_score"], reverse=True)
                print(f"{case_id}: " + ", ".join(f"#{r['candidate_id']}={r['saliency_score']:.3f}"
                                                   for r in ranked), flush=True)
        finally:
            cap.release()
    with (PRIVATE / "saliency_baseline.csv").open("w", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    main()
