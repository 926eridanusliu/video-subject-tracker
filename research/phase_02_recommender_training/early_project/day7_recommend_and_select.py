"""第 7 天：单主体视频的类别无关推荐与用户选择入口。

查看截至 1 秒的推荐：.venv/bin/python day7_recommend_and_select.py
选择并填文字：.venv/bin/python day7_recommend_and_select.py --choose 1 --text '今天休息'

这里只演示已有猫轨迹的单主体场景；不是训练好的推荐模型。
"""

import argparse
import csv
import statistics
import subprocess
import sys
from pathlib import Path

from day7_cat_track import overlap


ROOT = Path(__file__).resolve().parent
TRACK = ROOT / "work" / "day7_cat" / "cat_trajectory.csv"
VIDEO_WIDTH, VIDEO_HEIGHT = 720, 1280


def recommend(observed_until_s=1.0):
    with TRACK.open(newline="", encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file)
                if float(row["time_s"]) <= observed_until_s + 1e-6]
    if len(rows) < 4:
        return False, "观察到的连续位置太少"
    boxes = [tuple(float(row[key]) for key in ("x1", "y1", "x2", "y2")) for row in rows]
    area = statistics.median((b[2] - b[0]) * (b[3] - b[1]) /
                             (VIDEO_WIDTH * VIDEO_HEIGHT) for b in boxes)
    continuity = statistics.median(overlap(a, b) for a, b in zip(boxes, boxes[1:]))
    # 类别名称与检测器的分类分数都不参与判断。只检查存在、画面占比、相邻框连续性。
    accepted = area >= 0.05 and continuity >= 0.25
    explanation = (f"截至 {observed_until_s:g}s：{len(rows)} 个位置；"
                   f"主体占画面约 {area:.1%}；相邻框重叠中位数 {continuity:.2f}")
    return accepted, explanation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--choose", type=int, help="用户选择推荐编号 1；不填则只显示推荐")
    parser.add_argument("--text", help="选择后输入的跟随文字")
    parser.add_argument("--offset-x", type=float, default=0, help="文字左右偏移像素")
    parser.add_argument("--offset-y", type=float, default=0, help="文字上下偏移像素")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "work" / "day7_cat" / "cat_selected_text.mp4")
    args = parser.parse_args()
    accepted, reason = recommend()
    if not accepted:
        print("当前不推荐任何主体：", reason)
        if args.choose is not None:
            parser.error("当前没有可选择的推荐主体")
        return
    print("推荐 #1：给画面中的明显主体添加跟随文字。", reason)
    print("检测器可能误报类别；这个推荐未使用类别名称。")
    if args.choose is None:
        print("想使用它：.venv/bin/python day7_recommend_and_select.py --choose 1 --text '你想写的文字'")
        return
    if args.choose != 1 or not args.text or not args.text.strip():
        parser.error("请选择编号 1，并填写非空文字")
    subprocess.run([sys.executable, str(ROOT / "day7_cat_render.py"),
                    "--text", args.text, "--offset-x", str(args.offset_x),
                    "--offset-y", str(args.offset_y), "--output", str(args.output)], check=True)


if __name__ == "__main__":
    main()
