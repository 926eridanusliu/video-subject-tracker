"""Render one chosen visible track with a moving text label."""

from __future__ import annotations

import bisect
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


FONT_PATHS = [
    Path('/System/Library/Fonts/STHeiti Medium.ttc'),
    Path('/System/Library/Fonts/Hiragino Sans GB.ttc'),
    Path('/System/Library/Fonts/Supplemental/Arial Unicode.ttf'),
    Path('C:/Windows/Fonts/msyh.ttc'),
    Path('C:/Windows/Fonts/simsun.ttc'),
    Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'),
]


def read_timeline(path: Path) -> list[dict]:
    rows = []
    with path.open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            if row['read_status'] != 'ok' or row['error']:
                continue
            visible = set(filter(None, row['online_track_ids'].split(';')))
            visible.update(filter(None, row['online_carry_track_ids'].split(';')))
            boxes = {}
            for item in json.loads(row['tracks_json'] or '[]'):
                if item['track_id'] in visible and item['visible']:
                    boxes[item['track_id']] = item['box_xyxy']
            rows.append({'frame': int(row['frame_index']), 'time': float(row['time_s']),
                         'decision': row['decision'], 'boxes': boxes,
                         'preview': row['preview_file']})
    if not rows:
        raise ValueError('没有可用的检查点')
    return rows


def track_box_at(rows: list[dict], frame: int, track_id: str) -> list[float] | None:
    """Interpolate only between consecutive *visible* checkpoints of one identity."""
    frames = [row['frame'] for row in rows]
    index = bisect.bisect_right(frames, frame) - 1
    if index < 0 or track_id not in rows[index]['boxes']:
        return None
    first = rows[index]
    box = first['boxes'][track_id]
    if index + 1 >= len(rows):
        return box if frame == first['frame'] else None
    second = rows[index + 1]
    if track_id not in second['boxes']:
        return box if frame < second['frame'] else None
    ratio = (frame - first['frame']) / (second['frame'] - first['frame'])
    return [a + (b - a) * ratio for a, b in zip(box, second['boxes'][track_id])]


def make_panel(text: str, width: int, height: int) -> np.ndarray:
    font_path = next((p for p in FONT_PATHS if p.exists()), None)
    if font_path is None:
        raise FileNotFoundError('缺少可用的中英文字体')
    size = max(20, min(44, round(min(width, height) * .055)))
    while True:
        font = ImageFont.truetype(str(font_path), size)
        bounds = ImageDraw.Draw(Image.new('RGB', (1, 1))).textbbox((0, 0), text, font=font)
        text_w, text_h = bounds[2] - bounds[0], bounds[3] - bounds[1]
        if text_w + 36 < width - 16 or size <= 16:
            break
        size -= 2
    if text_w + 36 >= width:
        raise ValueError('文字太长，请缩短后再导出')
    panel_w, panel_h = text_w + 36, text_h + 24
    image = Image.new('RGBA', (panel_w, panel_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0, 0, panel_w - 1, panel_h - 1), radius=12,
                           fill=(8, 40, 60, 235), outline=(240, 198, 69, 240), width=2)
    draw.text((18 - bounds[0], 12 - bounds[1]), text, font=font, fill=(255, 255, 255, 255))
    return np.asarray(image)


def panel_position(box: list[float], scale: float, frame_size: tuple[int, int],
                   panel_size: tuple[int, int], angle: float) -> tuple[int, int]:
    """Place a text panel on a circular orbit around the selected box."""
    width, height = frame_size
    pw, ph = panel_size
    cx, cy = (box[0] + box[2]) * .5 * scale, (box[1] + box[3]) * .5 * scale
    bw, bh = (box[2] - box[0]) * scale, (box[3] - box[1]) * scale
    radius = max(bw, bh) / 2 + math.hypot(pw, ph) / 2 + max(8, min(width, height) * .015)
    radians = math.radians(angle)
    left = round(cx + math.cos(radians) * radius - pw / 2)
    top = round(cy + math.sin(radians) * radius - ph / 2)
    return (min(max(8, left), width - pw - 8),
            min(max(8, top), height - ph - 8))


def overlay_panel(frame: np.ndarray, panel: np.ndarray, box: list[float],
                  scale: float, angle: float = 270) -> None:
    height, width = frame.shape[:2]
    ph, pw = panel.shape[:2]
    left, y = panel_position(box, scale, (width, height), (pw, ph), angle)
    region = frame[y:y + ph, left:left + pw]
    alpha = panel[:, :, 3:4].astype(np.float32) / 255
    rgb = panel[:, :, :3][:, :, ::-1]
    region[:] = np.clip(rgb * alpha + region * (1 - alpha), 0, 255).astype(np.uint8)


def render_video(source: Path, timeline: Path, output: Path, track_id: str,
                 text: str, progress=None, max_side: int = 1080,
                 angle: float = 270) -> dict:
    if not math.isfinite(angle) or not 0 <= angle < 360:
        raise ValueError('文字方向必须在 0–359° 之间')
    rows = read_timeline(timeline)
    if not any(track_id in row['boxes'] for row in rows):
        raise ValueError('所选主体没有可见的推荐轨迹')
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError('无法读取原视频')
    fps = cap.get(cv2.CAP_PROP_FPS)
    source_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not fps or not source_w or not source_h or not count:
        cap.release()
        raise ValueError('视频帧率或尺寸无效')
    analysis_scale = min(1., 960 / max(source_w, source_h))
    analysis_w = round(source_w * analysis_scale)
    analysis_h = round(source_h * analysis_scale)
    output_scale = min(1., max_side / max(source_w, source_h))
    out_w, out_h = round(source_w * output_scale), round(source_h * output_scale)
    # Match the inference script's rounded resize dimensions exactly.
    xy_scale = out_w / analysis_w
    if abs(out_h / analysis_h - xy_scale) > .005:
        cap.release()
        raise ValueError('推理坐标与导出尺寸不一致')
    panel = make_panel(text, out_w, out_h)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'), fps, (out_w, out_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError('无法创建 MP4 导出文件')
    drawn = 0
    try:
        for index in range(count):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f'原视频在第 {index} 帧读取失败')
            if (out_w, out_h) != (source_w, source_h):
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            box = track_box_at(rows, index, track_id)
            if box is not None:
                overlay_panel(frame, panel, box, xy_scale, angle)
                drawn += 1
            writer.write(frame)
            if progress and (index % max(1, round(fps)) == 0 or index == count - 1):
                progress((index + 1) / count)
    finally:
        cap.release()
        writer.release()
    return {'frames': count, 'labeled_frames': drawn, 'fps': fps,
            'width': out_w, 'height': out_h, 'has_audio': False,
            'angle_degrees': angle}
