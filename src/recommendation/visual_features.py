"""Day 6: extract frozen pretrained ROI vectors from selected video frames.

Run: .venv/bin/python day6_visual_features.py
Outputs live in work/day6_features. No detector or recommendation model is trained.
Uses the already-cached Faster R-CNN backbone and ROI head. Its vectors describe
appearance, not an editorial recommendation score.
"""

import csv
from collections import defaultdict
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "work" / "day5_online" / "sampled_detections.csv"
OUTPUT = ROOT / "work" / "day6_features"
# These are inspection cases, not a validation split. Numbers refer to the
# original day-5 per-frame detections (before duplicate suppression).
SELECTED = {
    ("1", "2"): ("1", "2", "3", "4"),  # cup, table, duplicate bowl, plant
    ("3", "2"): ("1",),                  # cat (called dog by the detector)
    ("4", "2"): ("1", "2"),             # two waiting people
    ("4", "8"): ("4",),                  # passing woman (potential)
    ("4", "14"): ("5",),                 # passing man (potential)
}
FIELDS = ("video_id", "time_s", "candidate_in_frame", "detector_class",
          "human_note", "detector_score", "original_box", "feature_dim",
          "crop_context_cosine", "crop_scene_cosine")
NOTES = {
    ("1", "2", "1"): "coffee_cup_confirmed",
    ("1", "2", "2"): "background_table_confirmed",
    ("1", "2", "3"): "same_cup_duplicate_bowl",
    ("1", "2", "4"): "background_plant_confirmed",
    ("3", "2", "1"): "cat_confirmed",
    ("4", "2", "1"): "waiting_person_not_recommended",
    ("4", "2", "2"): "waiting_person_not_recommended",
    ("4", "8", "4"): "passing_woman_potential",
    ("4", "14", "5"): "passing_man_potential",
}


def original_box(row):
    return [float(row[name]) for name in ("x1", "y1", "x2", "y2")]


def expanded(box, width, height, scale=1.35):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half_width, half_height = (x2 - x1) * scale / 2, (y2 - y1) * scale / 2
    return [max(0, cx - half_width), max(0, cy - half_height),
            min(width, cx + half_width), min(height, cy + half_height)]


def get_frame(path, index):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"Could not read frame {index} in {path}")
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def detect_with_features(model, tensor):
    """Run the full-frame detector once and retain its exact ROI backbone maps.

    Temporary hooks only observe the current full-frame forward pass. Tiled
    detections do not overwrite the returned cache; it is never reused across
    frames. The model's original forward and postprocessing stay unchanged.
    """
    captured = {}
    def capture_transform(_module, _inputs, output):
        captured["sizes"] = list(output[0].image_sizes)
    def capture_backbone(_module, _inputs, output):
        captured["maps"] = output
    transform_hook = model.transform.register_forward_hook(capture_transform)
    backbone_hook = model.backbone.register_forward_hook(capture_backbone)
    try:
        prediction = model([tensor])[0]
    finally:
        transform_hook.remove()
        backbone_hook.remove()
    if "sizes" not in captured or "maps" not in captured:
        return prediction, None
    return prediction, (tuple(tensor.shape[-2:]), captured["sizes"], captured["maps"])


def encode_frame(model, weights, image, candidates, cached=None):
    original_width, original_height = image.size
    if cached is None:
        tensor = weights.transforms()(image)
        batch, _ = model.transform([tensor], None)
        image_sizes = batch.image_sizes
        visual_maps = model.backbone(batch.tensors)
    else:
        original_shape, image_sizes, visual_maps = cached
        if tuple(original_shape) != (original_height, original_width):
            raise ValueError("Backbone cache does not match frame dimensions")
    new_height, new_width = image_sizes[0]
    boxes = []
    for row in candidates:
        box = original_box(row)
        boxes.extend((box, expanded(box, original_width, original_height)))
    boxes.append([0, 0, original_width, original_height])
    resized = torch.tensor(boxes, dtype=torch.float32)
    resized[:, (0, 2)] *= new_width / original_width
    resized[:, (1, 3)] *= new_height / original_height
    pooled = model.roi_heads.box_roi_pool(visual_maps, [resized], image_sizes)
    vectors = F.normalize(model.roi_heads.box_head(pooled), dim=1)
    if not torch.isfinite(vectors).all():
        raise ValueError("Non-finite visual feature")
    return vectors.cpu()


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with SOURCE.open(newline="", encoding="utf-8") as handle:
        detections = list(csv.DictReader(handle))
    by_frame = defaultdict(dict)
    for row in detections:
        frame_key = row["video_id"], row["time_s"]
        if frame_key in SELECTED:
            by_frame[frame_key][row["candidate_in_frame"]] = row

    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights).eval().cpu()
    model.requires_grad_(False)
    assert not any(parameter.requires_grad for parameter in model.parameters())
    records, output = [], []
    with torch.inference_mode():
        for frame_key, numbers in SELECTED.items():
            candidates = [by_frame[frame_key][number] for number in numbers]
            image = get_frame(candidates[0]["video_file"], int(candidates[0]["frame_index"]))
            vectors = encode_frame(model, weights, image, candidates)
            scene = vectors[-1]
            for j, row in enumerate(candidates):
                crop, context = vectors[2 * j], vectors[2 * j + 1]
                identity = (*frame_key, row["candidate_in_frame"])
                records.append({"identity": identity, "crop": crop,
                                "context": context, "scene": scene.clone()})
                output.append({
                    "video_id": frame_key[0], "time_s": frame_key[1],
                    "candidate_in_frame": row["candidate_in_frame"],
                    "detector_class": row["class_name"],
                    "human_note": NOTES[identity], "detector_score": row["score"],
                    "original_box": " ".join(f"{v:.1f}" for v in original_box(row)),
                    "feature_dim": crop.numel(),
                    "crop_context_cosine": f"{torch.dot(crop, context).item():.4f}",
                    "crop_scene_cosine": f"{torch.dot(crop, scene).item():.4f}",
                })

    torch.save({"encoder": "fasterrcnn_mobilenet_v3_large_fpn frozen ROI box_head",
                "records": records, "feature_dim": records[0]["crop"].numel()},
               OUTPUT / "frozen_roi_features.pt")
    with (OUTPUT / "feature_index.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(output)
    v1 = {r["identity"][2]: r["crop"] for r in records if r["identity"][:2] == ("1", "2")}
    for name, a, b in (("cup / same-cup bowl", "1", "3"),
                       ("cup / background table", "1", "2"),
                       ("cup / background plant", "1", "4")):
        print(f"{name}: crop cosine={torch.dot(v1[a], v1[b]).item():.4f}")
    print(f"Frozen encoder, {len(records)} candidates, {records[0]['crop'].numel()} values per vector")
    print("Feature files:", OUTPUT / "feature_index.csv", OUTPUT / "frozen_roi_features.pt")


if __name__ == "__main__":
    main()
