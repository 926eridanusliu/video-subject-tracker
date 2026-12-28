"""Small, honest training demonstration on hand-checked online video tracks.

Run: .venv/bin/python day5_step5_online_retrain.py
Eight labeled tracks from five videos are far too few for an accuracy claim.
The two uncertain passersby and the no-candidate cloud scene are excluded.
"""

import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import torch
from torch import nn


ROOT = Path(__file__).resolve().parent
DIR = ROOT / "work" / "day5_online"
FEATURES = ("frame_area", "center_proximity", "mean_detector_score",
            "observed_hits", "crowd_density")


def rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def frame_size(video_file):
    cap = cv2.VideoCapture(video_file)
    if not cap.isOpened():
        raise FileNotFoundError(video_file)
    size = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    return size


def main():
    tracks = {r["track_id"]: r for r in rows(DIR / "provisional_tracks.csv")}
    detections = rows(DIR / "sampled_detections.csv")
    by_id = {(r["video_id"], r["time_s"], r["candidate_in_frame"]): r for r in detections}
    by_video_time = defaultdict(list)
    for r in detections:
        by_video_time[(r["video_id"], int(r["time_s"]))].append(r)

    examples = []
    sizes = {}
    for label in rows(DIR / "track_labels.csv"):
        if label["recommend_text"] == "":
            continue  # potential ≠ confirmed positive
        track = tracks[label["track_id"]]
        cutoff = int(label["observed_until_s"])
        observed = []
        for token in track["observations"].split():
            time, number = token.split("s#")
            if int(time) <= cutoff:
                observed.append(by_id[(track["video_id"], time, number)])
        if not observed:
            raise ValueError(f"No observations for {label['track_id']}")
        video = track["video_file"]
        if video not in sizes:
            sizes[video] = frame_size(video)
        width, height = sizes[video]
        # Features are calculated from the frames already seen up to cutoff.
        representative = max(observed, key=lambda r: float(r["score"]))
        x1, y1, x2, y2 = [float(representative[k]) for k in ("x1", "y1", "x2", "y2")]
        area = (x2 - x1) * (y2 - y1) / (width * height)
        distance = math.hypot((x1 + x2) / 2 / width - .5,
                              (y1 + y2) / 2 / height - .5)
        scene_counts = [len(by_video_time[(track["video_id"], t)])
                        for t in range(cutoff + 1)]
        features = [area, 1 - distance / math.sqrt(.5),
                    sum(float(r["score"]) for r in observed) / len(observed),
                    min(4, len(observed)) / 4,
                    math.log1p(sum(scene_counts) / len(scene_counts))]
        examples.append((label, track, features))

    x = torch.tensor([f for _, _, f in examples], dtype=torch.float32)
    y = torch.tensor([[float(l["recommend_text"])] for l, _, _ in examples])
    mean = x.mean(0)
    scale = x.std(0).clamp_min(.1)
    z = (x - mean) / scale
    counts = Counter(t["video_id"] for _, t, _ in examples)
    sample_weights = torch.tensor([[1 / counts[t["video_id"]]] for _, t, _ in examples])

    torch.manual_seed(12)
    model = nn.Linear(len(FEATURES), 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=.02, weight_decay=.03)
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    for epoch in range(201):
        optimizer.zero_grad()
        loss = (criterion(model(z), y) * sample_weights).sum() / sample_weights.sum()
        loss.backward()
        optimizer.step()
        if epoch in (0, 50, 200):
            print(f"epoch {epoch}: train loss {loss.item():.4f}")

    model.eval()
    with torch.inference_mode():
        scores = torch.sigmoid(model(z)).flatten().tolist()
    results = []
    for (label, track, feature), score in zip(examples, scores):
        results.append({"track_id": label["track_id"], "video_id": track["video_id"],
                        "human_object": label["human_object"],
                        "human_recommend": label["recommend_text"],
                        "cutoff_s": label["observed_until_s"],
                        "training_score": f"{score:.3f}",
                        **{name: f"{value:.3f}" for name, value in zip(FEATURES, feature)}})
        print(f"{label['track_id']} {label['human_object']}: human={label['recommend_text']}, "
              f"TRAIN score={score:.3f}")
    with (DIR / "online_training_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    torch.save({"weights": model.state_dict(), "feature_names": FEATURES,
                "feature_mean": mean, "feature_scale": scale,
                "training_tracks": [r["track_id"] for r in results]},
               DIR / "online_recommender_demo.pt")
    print("Training-set scores only: no independent held-out accuracy estimate.")


if __name__ == "__main__":
    main()
