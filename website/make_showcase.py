"""Build a silent, 18-second product walkthrough around the actual v17 cat export.

The first 9.5 seconds are a condensed UI illustration. The final 8.3 seconds
are decoded frames from the unaltered local v17 export (scaled into the layout).
Run from the project root with a Python environment containing OpenCV and Pillow.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/uploads/b330b8122670.mov"
EXPORT = ROOT / "data/runs/b330b8122670/export_930a57e26d7d.mp4"
TIMELINE = ROOT / "data/runs/b330b8122670/inference/timeline.csv"
OUT = ROOT / "website/assets/cat_showcase.webm"
POSTER = ROOT / "website/assets/cat_showcase_poster.jpg"
FONT_PATH = next(path for path in (
    Path("/System/Library/Fonts/Hiragino Sans GB.ttc"),
    Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
) if path.exists())
W, H, FPS = 1600, 900, 24
DELIVERY_SIZE = (800, 450)
START_FINAL = 9.5
TOTAL = START_FINAL + 250 / 30
VIDEO_BOX = (1075, 55, 1518, 843)
INK = "#f7faf9"
MUTED = "#a9bfca"
TEAL = "#5ce0d8"
GOLD = "#f0c645"


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_PATH), size)


F = {size: font(size) for size in (16, 18, 21, 24, 27, 30, 38, 44, 56, 68)}


def text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], value: str,
         size: int, fill: str = INK) -> None:
    draw.text(xy, value, font=F[size], fill=fill, stroke_width=0)


def round_box(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int],
              fill: str, outline: str | None = None, radius: int = 22,
              width: int = 2) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def ease(value: float) -> float:
    x = max(0., min(1., value))
    return x * x * (3 - 2 * x)


def lerp(a: float, b: float, x: float) -> float:
    return a + (b - a) * ease(x)


def cursor(draw: ImageDraw.ImageDraw, x: float, y: float,
           clicking: bool = False) -> None:
    px, py = round(x), round(y)
    points = [(px, py), (px + 3, py + 31), (px + 11, py + 23),
              (px + 21, py + 45), (px + 31, py + 40),
              (px + 20, py + 19), (px + 34, py + 18)]
    draw.polygon([(a + 4, b + 5) for a, b in points], fill="#061b28")
    draw.polygon(points, fill="#ffffff", outline="#09293b", width=2)
    if clicking:
        draw.ellipse((px - 16, py - 16, px + 16, py + 16), outline=GOLD, width=4)


def background() -> Image.Image:
    arr = np.zeros((H, W, 3), np.uint8)
    for y in range(H):
        k = y / H
        arr[y, :, :] = [round(6 + 4 * k), round(29 + 16 * k), round(45 + 19 * k)]
    image = Image.fromarray(arr, "RGB")
    d = ImageDraw.Draw(image)
    d.ellipse((1060, -260, 1860, 540), fill="#0d3544")
    d.ellipse((-420, 570, 310, 1300), fill="#0b3444")
    return image


BASE = background()


class Decoder:
    def __init__(self, path: Path) -> None:
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.last_index = -1
        self.last_frame = None

    def frame(self, seconds: float) -> Image.Image:
        index = max(0, min(self.count - 1, round(seconds * self.fps)))
        if index < self.last_index:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            self.last_index = index - 1
        while self.last_index < index:
            okay, frame = self.cap.read()
            if not okay:
                raise RuntimeError(f"Decode failed at {index}")
            self.last_frame = frame
            self.last_index += 1
        assert self.last_frame is not None
        return Image.fromarray(cv2.cvtColor(self.last_frame, cv2.COLOR_BGR2RGB))

    def close(self) -> None:
        self.cap.release()


def boxes() -> list[tuple[int, tuple[float, float, float, float]]]:
    out = []
    with TIMELINE.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if "T001" not in row["online_track_ids"].split(";"):
                continue
            import json
            for item in json.loads(row["tracks_json"]):
                if item["track_id"] == "T001" and item["visible"]:
                    out.append((int(row["frame_index"]), tuple(item["box_xyxy"])))
    return out


BOXES = boxes()


def tracked_box(seconds: float) -> tuple[float, float, float, float]:
    index = seconds * 30
    for n, (frame, box) in enumerate(BOXES):
        if index <= frame:
            if n == 0:
                return box
            prev_frame, prev_box = BOXES[n - 1]
            k = max(0., min(1., (index - prev_frame) / (frame - prev_frame)))
            return tuple(a + (b - a) * k for a, b in zip(prev_box, box))
    return BOXES[-1][1]


def video_panel(image: Image.Image, time: float, raw: Decoder,
                rendered: Decoder, final: bool) -> tuple[float, float, float, float] | None:
    x1, y1, x2, y2 = VIDEO_BOX
    d = ImageDraw.Draw(image)
    round_box(d, (x1 - 14, y1 - 14, x2 + 14, y2 + 14), "#16465a", radius=32)
    if time < 1.55 and not final:
        round_box(d, (x1, y1, x2, y2), "#112f40", radius=20)
        text(d, (x1 + 84, y1 + 340), "视频预览将在这里出现", 24, MUTED)
        return None
    footage_time = max(0., min(250 / 30 - 1 / 30, (time - 1.55) * .91))
    use_export = final or time >= 7.05
    if final:
        footage_time = min(250 / 30 - 1 / 30, time - START_FINAL)
    frame = (rendered if use_export else raw).frame(footage_time)
    image.paste(frame.resize((x2 - x1, y2 - y1), Image.Resampling.LANCZOS), (x1, y1))
    d = ImageDraw.Draw(image)
    d.rounded_rectangle((x1, y1, x2, y2), radius=6, outline="#6e9ba8", width=2)
    if 3.8 <= time < 7.05 and not final:
        bx = tracked_box(footage_time)
        sx, sy = (x2 - x1) / 720, (y2 - y1) / 1280
        coords = (round(x1 + bx[0] * sx), round(y1 + bx[1] * sy),
                  round(x1 + bx[2] * sx), round(y1 + bx[3] * sy))
        d.rectangle(coords, outline=TEAL, width=4)
        round_box(d, (coords[0], coords[1] - 35, coords[0] + 118,
                      coords[1] - 3), "#07374c", radius=7)
        text(d, (coords[0] + 8, coords[1] - 34), "T001 猫", 21, TEAL)
        return coords
    return None


def steps(draw: ImageDraw.ImageDraw, current: int) -> None:
    labels = ["导入", "分析", "加文字", "导出"]
    for n, label in enumerate(labels):
        x = 500 + n * 150
        round_box(draw, (x, 42, x + 132, 85),
                  "#195361" if n == current else "#183b4c", radius=18)
        text(draw, (x + 20, 48), f"{n + 1:02d}  {label}", 21,
             TEAL if n == current else MUTED)


def workflow(image: Image.Image, t: float, raw: Decoder,
             rendered: Decoder) -> None:
    d = ImageDraw.Draw(image)
    text(d, (70, 36), "视频主体跟随", 30)
    text(d, (72, 96), "操作步骤示意 · 过程已加速", 18, MUTED)
    stage = 0 if t < 2.45 else 1 if t < 5 else 2 if t < 8 else 3
    steps(d, stage)
    round_box(d, (65, 158, 997, 838), "#102f42", outline="#29566b", radius=28)
    if stage == 0:
        text(d, (120, 202), "把视频拖进来", 56)
        text(d, (121, 286), "从一段真实素材开始", 27, MUTED)
        round_box(d, (122, 371, 933, 483), "#1b4255", outline="#3d7185", radius=18)
        text(d, (151, 396), "cat.mov", 38)
        text(d, (729, 413), "8.3 秒", 24, MUTED)
        round_box(d, (122, 590, 458, 674), TEAL, radius=15)
        text(d, (202, 605), "导入视频", 38, "#0a2b3d")
        x = lerp(764, 278, (t - .25) / 1.1)
        y = lerp(728, 626, (t - .25) / 1.1)
        cursor(d, x, y, 1.23 < t < 1.48)
    elif stage == 1:
        text(d, (120, 202), "找到画面中的猫", 56)
        text(d, (121, 286), "检测候选，再选择可跟随的主体", 27, MUTED)
        round_box(d, (122, 385, 935, 507), "#1b4255", radius=18)
        text(d, (151, 399), "模型分析", 30)
        progress = ease((t - 2.68) / 1.12)
        round_box(d, (151, 460, 879, 475), "#36576a", radius=8)
        if progress:
            round_box(d, (151, 460, 151 + round(728 * progress), 475), TEAL, radius=8)
        if t >= 3.8:
            round_box(d, (122, 555, 617, 647), "#144c50", outline=TEAL, radius=17)
            text(d, (153, 572), "✓  发现 1 个可选主体", 30, TEAL)
        cursor(d, 728, 607)
    elif stage == 2:
        text(d, (120, 202), "选中它，写一句话", 56)
        text(d, (121, 286), "文字的位置可以围绕主体调整", 27, MUTED)
        round_box(d, (122, 366, 935, 454), "#164d54", outline=TEAL, radius=15)
        text(d, (156, 381), "✓   T001 · 猫", 30)
        text(d, (122, 483), "显示文字", 24, MUTED)
        round_box(d, (122, 527, 935, 617), "#1c4153", outline="#6e9ba8", radius=15)
        chars = max(0, min(4, math.ceil((t - 6.00) / .23)))
        text(d, (151, 543), "一起玩耍"[:chars], 38)
        if 6.0 <= t < 7.0:
            cursor(d, 462, 570, 6.02 < t < 6.23)
        elif t >= 7.0:
            round_box(d, (122, 665, 656, 745), "#183b4b", radius=15)
            text(d, (153, 681), "文字方向：360° 自由调整", 27, GOLD)
            cursor(d, lerp(520, 692, (t - 7.05) / .6),
                   lerp(569, 495, (t - 7.05) / .6), 7.58 < t < 7.8)
    else:
        text(d, (120, 202), "导出跟随成片", 56)
        text(d, (121, 286), "把文字与选中的轨迹合成到视频", 27, MUTED)
        round_box(d, (122, 394, 935, 498), GOLD, radius=18)
        text(d, (369, 416), "导出 MP4", 38, "#153342")
        if t < 8.8:
            cursor(d, lerp(837, 490, (t - 8.0) / .35),
                   lerp(650, 432, (t - 8.0) / .35), 8.38 < t < 8.6)
        else:
            progress = ease((t - 8.85) / .52)
            round_box(d, (151, 574, 902, 593), "#36576a", radius=9)
            round_box(d, (151, 574, 151 + round(751 * progress), 593), TEAL, radius=9)
            if t >= 9.34:
                text(d, (158, 626), "✓  导出成功", 38, TEAL)
    video_panel(image, t, raw, rendered, False)


def final_scene(image: Image.Image, t: float, raw: Decoder,
                rendered: Decoder) -> None:
    d = ImageDraw.Draw(image)
    round_box(d, (65, 80, 1005, 818), "#102f42", outline="#296177", radius=30)
    round_box(d, (125, 147, 482, 200), "#19575b", radius=22)
    text(d, (151, 154), "v17 实际导出成片", 24, TEAL)
    text(d, (124, 282), "文字，", 68)
    text(d, (124, 376), "跟着它走。", 68, TEAL)
    text(d, (129, 516), "猫移动时，文字仍沿着同一主体跟随。", 27, MUTED)
    if t >= 14.6:
        round_box(d, (126, 615, 756, 686), GOLD, radius=17)
        text(d, (158, 627), "试试你的视频  →", 30, "#173749")
        text(d, (130, 715), "video.ariana0926.com", 30, INK)
    video_panel(image, t, raw, rendered, True)
    text(d, (1074, 853), "Riverarvi / Wikimedia Commons · CC BY-SA 4.0", 16, MUTED)


def build() -> None:
    for path in (SOURCE, EXPORT, TIMELINE):
        if not path.is_file():
            raise FileNotFoundError(path)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(OUT), cv2.VideoWriter_fourcc(*"VP80"), FPS, DELIVERY_SIZE)
    if not writer.isOpened():
        raise RuntimeError("WebM VP8 encoder unavailable")
    raw, rendered = Decoder(SOURCE), Decoder(EXPORT)
    frames = round(TOTAL * FPS)
    try:
        for n in range(frames):
            t = n / FPS
            image = BASE.copy()
            if t < START_FINAL:
                workflow(image, t, raw, rendered)
            else:
                final_scene(image, t, raw, rendered)
            if n == round(12.0 * FPS):
                image.resize((960, 540), Image.Resampling.LANCZOS).save(POSTER, quality=85, optimize=True)
            image = image.resize(DELIVERY_SIZE, Image.Resampling.LANCZOS)
            writer.write(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
            if n % FPS == 0:
                print(f"{n // FPS:02d}/{math.ceil(TOTAL)}s", flush=True)
    finally:
        writer.release()
        raw.close()
        rendered.close()
    check = cv2.VideoCapture(str(OUT))
    count = round(check.get(cv2.CAP_PROP_FRAME_COUNT))
    check.release()
    if count != frames:
        raise RuntimeError(f"Expected {frames} frames; got {count}")
    print(f"{OUT} — {frames / FPS:.2f}s — {OUT.stat().st_size} bytes")


if __name__ == "__main__":
    build()
