"""在完全未参加训练的月亮视频上应用第 5 天的小推荐器。

运行：.venv/bin/python day5_step3_holdout_moon.py
四个时间点是同一个月亮，不是四份独立测试样本。
"""

import csv
from collections import defaultdict

import torch
from torch import nn

from day5_step2_train_recommender import OUT, FEATURES, dimensions, feature_values, read_rows


def main():
    rows = [row for row in read_rows(OUT / "sampled_detections.csv")
            if row["video_id"] == "4"]
    if not rows:
        raise ValueError("候选表中没有视频 4；请先用四段视频运行 day5_step1_detect.py")
    frame_rows = defaultdict(list)
    for row in rows:
        frame_rows[row["time_s"]].append(row)
    checkpoint = torch.load(OUT / "recommender_demo.pt", map_location="cpu",
                            weights_only=True)
    if tuple(checkpoint["feature_names"]) != FEATURES:
        raise ValueError("模型和特征顺序不一致")
    model = nn.Linear(len(FEATURES), 1)
    model.load_state_dict(checkpoint["weights"])
    model.eval()
    width, height = dimensions(rows[0]["video_file"])
    result = []
    for row in rows:
        features = feature_values(row, frame_rows[row["time_s"]], width, height)
        x = torch.tensor([features], dtype=torch.float32)
        with torch.inference_mode():
            score = torch.sigmoid(model(x)).item()
        result.append({
            "video_id": 4, "time_s": row["time_s"],
            "candidate_in_frame": row["candidate_in_frame"],
            "model_class": row["class_name"], "human_class": "moon",
            "human_recommend": 1, "model_score": f"{score:.3f}",
            **{name: f"{value:.3f}" for name, value in zip(FEATURES, features)},
        })
        print(f"{row['time_s']}s：检测器称 {row['class_name']}；"
              f"推荐分数 {score:.3f}；相对大小 {features[0]:.3f}")
    path = OUT / "holdout_moon_predictions.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    print("月亮是未参与训练的 1 个视频、1 个对象；四行不能当四次独立验证。")


if __name__ == "__main__":
    main()
