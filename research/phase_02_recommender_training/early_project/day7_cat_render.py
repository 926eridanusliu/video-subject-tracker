"""把自动生成的猫轨迹传给第 7 天的文字效果绘制器。

运行：.venv/bin/python day7_cat_render.py --text '喵，今天休息'
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import ImageFont

from day7_text_follow import FONT, paint_text, smooth_path


ROOT = Path(__file__).resolve().parent
VIDEO = ROOT / "work" / "Cat_Plays.webm"
TRACK = ROOT / "work" / "day7_cat" / "cat_trajectory.csv"
OUTPUT = ROOT / "work" / "day7_cat" / "cat_text_follow.mp4"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", default="喵，今天休息")
    parser.add_argument("--smooth", type=float, default=0.32)
    parser.add_argument("--offset-x", type=float, default=0)
    parser.add_argument("--offset-y", type=float, default=0)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if not args.text.strip() or args.smooth < 0:
        parser.error("文字不能为空，平滑尺度不能小于 0")

    with TRACK.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if len(rows) < 2:
        raise ValueError("自动轨迹不足两个点，无法导出")
    frames = np.array([int(row["frame_index"]) for row in rows])
    centers = np.array([(float(row["x1"]) + float(row["x2"])) / 2 for row in rows])
    tops = np.array([float(row["y1"]) for row in rows])
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise FileNotFoundError(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or count <= 0 or frames[0] != 0 or count - frames[-1] > fps * 0.4:
        cap.release()
        raise ValueError("轨迹未覆盖视频主要时长")
    if np.max(np.diff(frames)) > fps * 0.6:
        cap.release()
        raise ValueError("检测连续中断超过 0.6 秒，需先检查轨迹")
    timeline = np.arange(count)
    path_x = smooth_path(np.interp(timeline, frames, centers), fps, args.smooth)
    path_top = smooth_path(np.interp(timeline, frames, tops), fps, args.smooth)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("不能创建输出文件")
    font = ImageFont.truetype(str(FONT), 42)
    try:
        for frame_no in range(count):
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError(f"原视频第 {frame_no} 帧读取失败")
            writer.write(paint_text(bgr, args.text, float(path_x[frame_no]),
                                    float(path_top[frame_no]), frame_no / fps, font,
                                    args.offset_x, args.offset_y))
    finally:
        cap.release()
        writer.release()
    print(f"输出 {args.output}；{count} 帧，{count / fps:.2f} 秒")
    print("轨迹自动生成；此脚本只使用轨迹位置，原模型类别误判不会直接写入视频。")


if __name__ == "__main__":
    main()
