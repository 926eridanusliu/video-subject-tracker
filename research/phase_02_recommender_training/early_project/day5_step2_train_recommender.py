"""第 5 天：用 8 个真实标注候选演示 PyTorch 推荐打分训练。

运行：.venv/bin/python day5_step2_train_recommender.py
这是训练流程练习：同一海鸥视频的多个样本，尚无有效的独立验证集。
"""

import csv
from collections import defaultdict
from pathlib import Path

import cv2
import torch
from torch import nn


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "work" / "day5_candidates"
FEATURES = ("relative_area", "center_proximity", "detector_score")


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def dimensions(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    return width, height


def area(row):
    return max(0.0, float(row["x2"]) - float(row["x1"])) * max(
        0.0, float(row["y2"]) - float(row["y1"]))


def feature_values(row, frame_rows, width, height):
    """只从当前已看到的画面计算特征，供训练与新视频复用。"""
    max_area = max(area(item) for item in frame_rows)
    cx = (float(row["x1"]) + float(row["x2"])) / 2
    cy = (float(row["y1"]) + float(row["y2"])) / 2
    center_proximity = 1 - min(1.0, ((cx / width - .5) ** 2 +
                                      (cy / height - .5) ** 2) ** .5 / .7071)
    return [area(row) / max_area if max_area else 0,
            center_proximity, float(row["score"])]


def main():
    detections = read_rows(OUT / "sampled_detections.csv")
    labels = read_rows(OUT / "snapshot_labels.csv")
    # 相同视频与时刻的所有检测框，用于计算“相对于同画面其他候选的大小”。
    by_frame = defaultdict(list)
    by_id = {}
    for row in detections:
        frame_key = (row["video_id"], row["time_s"])
        by_frame[frame_key].append(row)
        by_id[(*frame_key, row["candidate_in_frame"])] = row

    video_sizes = {}
    examples = []
    for label in labels:
        key = (label["video_id"], label["time_s"], label["candidate_in_frame"])
        if key not in by_id:
            raise ValueError(f"找不到候选框：{key}")
        row = by_id[key]
        if row["video_file"] not in video_sizes:
            video_sizes[row["video_file"]] = dimensions(row["video_file"])
        width, height = video_sizes[row["video_file"]]
        examples.append((label, row, feature_values(row, by_frame[key[:2]],
                                                    width, height)))

    x = torch.tensor([features for _, _, features in examples], dtype=torch.float32)
    y = torch.tensor([[float(label["recommend_text"])] for label, _, _ in examples],
                     dtype=torch.float32)
    if y.min() == y.max():
        raise ValueError("至少需要一个正例和一个负例；不能凭空制造标签")

    torch.manual_seed(7)
    model = nn.Linear(len(FEATURES), 1)
    before = model.weight.detach().clone()
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=.05)
    print(f"x.shape={tuple(x.shape)}，y.shape={tuple(y.shape)}；特征：{FEATURES}")
    print("真实标签：", y.squeeze(1).int().tolist())
    for epoch in range(301):
        optimizer.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()
        if epoch in (0, 50, 150, 300):
            print(f"epoch {epoch:3d}，训练 loss={loss.item():.4f}")
    after = model.weight.detach()
    print("训练前权重：", [round(v, 3) for v in before[0].tolist()])
    print("训练后权重：", [round(v, 3) for v in after[0].tolist()])

    model.eval()
    with torch.inference_mode():
        scores = torch.sigmoid(model(x)).squeeze(1).tolist()
    predictions = []
    for (label, row, features), score in zip(examples, scores):
        predictions.append({
            "video_id": label["video_id"], "time_s": label["time_s"],
            "candidate_in_frame": label["candidate_in_frame"],
            "model_class": row["class_name"], "human_class": label["human_class"],
            "human_recommend": label["recommend_text"], "model_score": f"{score:.3f}",
            **{name: f"{value:.3f}" for name, value in zip(FEATURES, features)},
        })
    for row in sorted(predictions, key=lambda r: (r["video_id"], r["time_s"],
                                                  -float(r["model_score"]))):
        print(f"视频 {row['video_id']} {row['time_s']}s #{row['candidate_in_frame']}: "
              f"人工={row['human_recommend']}，模型分={row['model_score']}，"
              f"相对大小={row['relative_area']}")

    csv_path = OUT / "training_predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    torch.save({"weights": model.state_dict(), "feature_names": FEATURES},
               OUT / "recommender_demo.pt")
    print("结果已保存；这些是训练样本上的分数，没有独立验证准确率。")


if __name__ == "__main__":
    main()
