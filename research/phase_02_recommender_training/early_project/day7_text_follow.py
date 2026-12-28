"""第 7 天：把用户输入的文字贴在已审核轨迹旁，导出跟随预览。

例：.venv/bin/python day7_text_follow.py --text '继续向前'
可通过 --output 指定导出位置。演示只使用篮球视频前约 4 秒的审核轨迹。
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
VIDEO = ROOT / "work" / "basketball_sample.mp4"
TRACK = ROOT / "work" / "day3_outputs" / "approved_trajectory.csv"
FONT = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")


def read_anchors():
    with TRACK.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if len(rows) < 2:
        raise ValueError("已审核轨迹至少需要两个时间点")
    # 文字跟随框的上沿附近；同一段画面里始终相对该主体定位。
    frames = np.array([int(row["frame_index"]) for row in rows])
    centers = np.array([(float(row["x1"]) + float(row["x2"])) / 2 for row in rows])
    tops = np.array([float(row["y1"]) for row in rows])
    if len(set(frames)) != len(frames):
        raise ValueError("轨迹包含重复帧号")
    return frames, centers, tops


def smooth_path(values, fps, window_s):
    """仅平滑文字位置，不更改已审核的人物框；对称窗口适用于离线导出。"""
    sigma = window_s * fps
    if sigma <= 0:
        return values.copy()
    radius = max(1, round(3 * sigma))
    steps = np.arange(-radius, radius + 1, dtype=float)
    weights = np.exp(-0.5 * (steps / sigma) ** 2)
    weights /= weights.sum()
    padded = np.pad(values, (radius, radius), mode="edge")
    return np.convolve(padded, weights, mode="valid")


def paint_text(bgr, text, cx, top, elapsed_s, font, offset_x=0, offset_y=0):
    height, width = bgr.shape[:2]
    overlay = Image.new("RGBA", (width, height))
    draw = ImageDraw.Draw(overlay)
    bounds = draw.textbbox((0, 0), text, font=font, stroke_width=0)
    text_w = bounds[2] - bounds[0]
    text_h = bounds[3] - bounds[1]
    pad_x, pad_y = 24, 14
    panel_w, panel_h = text_w + pad_x * 2, text_h + pad_y * 2
    if panel_w > width - 24:
        raise ValueError("文字过长：请缩短文字或调整字体大小")

    # 每个原视频帧都根据轨迹插值定位；前 0.4 秒做淡入和轻微上浮。
    progress = min(1.0, elapsed_s / 0.4)
    ease = 1 - (1 - progress) ** 3
    left = max(12, min(width - panel_w - 12, round(cx - panel_w / 2 + offset_x)))
    y = round(top - panel_h - 22 - (1 - ease) * 15 + offset_y)
    y = max(12, min(height - panel_h - 12, y))
    opacity = round(255 * ease)

    draw.rounded_rectangle((left + 3, y + 5, left + panel_w + 3, y + panel_h + 5),
                           radius=16, fill=(0, 0, 0, round(110 * ease)))
    draw.rounded_rectangle((left, y, left + panel_w, y + panel_h),
                           radius=16, fill=(22, 28, 33, round(200 * ease)),
                           outline=(255, 208, 80, round(210 * ease)), width=2)
    draw.text((left + pad_x - bounds[0], y + pad_y - bounds[1]), text,
              font=font, fill=(255, 255, 255, opacity))
    base = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    result = Image.alpha_composite(base, overlay).convert("RGB")
    return cv2.cvtColor(np.asarray(result), cv2.COLOR_RGB2BGR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", default="继续向前", help="用户希望跟着主体移动的文字")
    parser.add_argument("--smooth", type=float, default=0.32,
                        help="文字轨迹平滑窗口（秒）；0 为原版，默认 0.32")
    parser.add_argument("--offset-x", type=float, default=0, help="文字相对主体左右移动的像素")
    parser.add_argument("--offset-y", type=float, default=0, help="文字相对主体上下移动的像素")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "work" / "day7_text_follow_smooth.mp4")
    args = parser.parse_args()
    if not args.text.strip():
        parser.error("文字不能为空")
    if args.smooth < 0:
        parser.error("--smooth 不能是负数")
    if not FONT.exists():
        raise FileNotFoundError(f"找不到中文字体：{FONT}")
    frames, centers, tops = read_anchors()
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise FileNotFoundError(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    if fps <= 0 or not writer.isOpened():
        cap.release()
        raise RuntimeError("视频编码器或原视频帧率不可用")
    font = ImageFont.truetype(str(FONT), 42)
    timeline = np.arange(int(frames[-1]) + 1)
    raw_x = np.interp(timeline, frames, centers)
    raw_top = np.interp(timeline, frames, tops)
    path_x = smooth_path(raw_x, fps, args.smooth)
    path_top = smooth_path(raw_top, fps, args.smooth)
    written = 0
    try:
        for frame_no in range(int(frames[-1]) + 1):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"无法读取原视频第 {frame_no} 帧")
            x = float(path_x[frame_no])
            y = float(path_top[frame_no])
            writer.write(paint_text(frame, args.text, x, y, frame_no / fps, font,
                                    args.offset_x, args.offset_y))
            written += 1
    finally:
        cap.release()
        writer.release()
    print(f"输出：{args.output}；{written} 帧，{written / fps:.2f} 秒，{width}×{height}")
    print(f"平滑窗口：{args.smooth:.2f}s；文字高度每帧最大变化："
          f"{np.max(np.abs(np.diff(raw_top))):.1f}px → "
          f"{np.max(np.abs(np.diff(path_top))):.1f}px")
    print("演示只使用已审核单人轨迹；OpenCV 导出的预览不含原视频音轨。")


if __name__ == "__main__":
    main()
