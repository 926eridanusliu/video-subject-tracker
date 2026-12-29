"""Render independent visible tracks with moving text labels."""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from src.pipelines.media import analysis_dimensions
from src.tracking.keyframes import box_at, corrected_anchors, track_anchors, validate_keyframes
from src.tracking.repair import resolve_repairs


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
    anchors = track_anchors(rows, track_id)
    return box_at(anchors, [f for f, _ in anchors], frame)


def validate_style(value: dict | None = None) -> dict:
    """Validate user-facing style; legacy requests retain the original design."""
    if value is None:
        return {'font_size': None, 'text_color': '#FFFFFF',
                'background_color': '#08283C', 'background_opacity': 92,
                'legacy_outline': True}
    if not isinstance(value, dict):
        raise ValueError('文字样式无效')
    def integer(key, default, lo, hi):
        v = value.get(key, default)
        if isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) or int(v) != v or not lo <= v <= hi:
            raise ValueError(f'{key} 必须是 {lo}–{hi} 的整数')
        return int(v)
    def color(key, default):
        v = value.get(key, default)
        if not isinstance(v, str) or not re.fullmatch(r'#[0-9a-fA-F]{6}', v):
            raise ValueError(f'{key} 必须是 #RRGGBB 颜色')
        return v.upper()
    return {'font_size': integer('font_size', 32, 16, 96),
            'text_color': color('text_color', '#FFFFFF'),
            'background_color': color('background_color', '#163A87'),
            'background_opacity': integer('background_opacity', 92, 0, 100),
            'legacy_outline': False}


def output_dimensions(width: int, height: int, max_side: int | None = 1080) -> tuple[int, int]:
    scale = 1. if max_side is None else min(1., max_side / max(width, height))
    return (max(2, round(width * scale) // 2 * 2), max(2, round(height * scale) // 2 * 2))


def make_panel(text: str, width: int, height: int, style: dict | None = None, pixel_scale: tuple[float, float] = (1., 1.)) -> np.ndarray:
    style = validate_style(style)
    font_path = next((p for p in FONT_PATHS if p.exists()), None)
    if font_path is None:
        raise FileNotFoundError('缺少可用的中英文字体')
    size = style['font_size'] or max(20, min(44, round(min(width, height) * .055)))
    # The reference RGBA bitmap is shared by the editor and standard export.
    # Fit long text within the actual exported frame without horizontal distortion.
    while True:
        font = ImageFont.truetype(str(font_path), size)
        bounds = ImageDraw.Draw(Image.new('RGB', (1, 1))).textbbox((0, 0), text, font=font)
        text_w, text_h = bounds[2] - bounds[0], bounds[3] - bounds[1]
        pad_x, pad_y = max(8, round(size * .46)), max(5, round(size * .31))
        if style['legacy_outline']:
            pad_x, pad_y = 18, 12
        panel_w, panel_h = text_w + 2 * pad_x, text_h + 2 * pad_y
        if panel_w <= width - 16 and panel_h <= height - 16:
            break
        if size <= 16:
            raise ValueError('文字太长或视频太小，请缩短文字后再导出')
        size = max(16, size - 2)
    # Fit at the same reference size as the preview, then rasterize the text
    # again at native resolution. Do not upscale the reference bitmap.
    sx, sy = pixel_scale
    base_h = panel_h
    panel_w, panel_h = round(panel_w * sx), round(panel_h * sy)
    if (sx, sy) != (1., 1.):
        font = ImageFont.truetype(str(font_path), max(1, round(size * min(sx, sy))))
        bounds = ImageDraw.Draw(Image.new('RGB', (1, 1))).textbbox((0, 0), text, font=font)
        pad_x = (panel_w - (bounds[2] - bounds[0])) // 2
        pad_y = (panel_h - (bounds[3] - bounds[1])) // 2
    opacity = round(style['background_opacity'] * 255 / 100)
    image = Image.new('RGBA', (panel_w, panel_h), (0, 0, 0, 0))
    if opacity:
        ImageDraw.Draw(image).rounded_rectangle((0, 0, panel_w - 1, panel_h - 1),
            radius=round(min(12, base_h // 3) * min(sx, sy)), fill=style['background_color'] + f'{opacity:02X}',
            outline=(240, 198, 69, 240) if style['legacy_outline'] else None, width=max(1, round(2 * min(sx, sy))))
    # Composite the antialiased text separately; the background can be 0% opaque.
    glyph = Image.new('RGBA', image.size)
    ImageDraw.Draw(glyph).text((pad_x - bounds[0], pad_y - bounds[1]), text,
                              font=font, fill=style['text_color'] + 'FF')
    return np.asarray(Image.alpha_composite(image, glyph))


def panel_position(box: list[float], scale: float | tuple[float, float], frame_size: tuple[int, int],
                   panel_size: tuple[int, int], angle: float) -> tuple[int, int]:
    """Place a text panel on a circular orbit around the selected box."""
    width, height = frame_size
    pw, ph = panel_size
    sx, sy = (scale, scale) if isinstance(scale, (int, float)) else scale
    cx, cy = (box[0] + box[2]) * .5 * sx, (box[1] + box[3]) * .5 * sy
    bw, bh = (box[2] - box[0]) * sx, (box[3] - box[1]) * sy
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
    composite_panel(frame, panel, left, y)


def composite_panel(frame, panel, left, y):
    ph, pw = panel.shape[:2]
    region = frame[y:y + ph, left:left + pw]
    alpha = panel[:, :, 3:4].astype(np.float32) / 255
    rgb = panel[:, :, :3][:, :, ::-1]
    region[:] = np.clip(rgb * alpha + region * (1 - alpha), 0, 255).astype(np.uint8)


MAX_LAYERS = 20


def validate_layers(value, rows, frame_count, width, height):
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_LAYERS:
        raise ValueError(f'请选择 1–{MAX_LAYERS} 个带文字的主体')
    visible = {tid for row in rows for tid in row['boxes']}
    seen, result = set(), []
    for layer in value:
        if not isinstance(layer, dict):
            raise ValueError('文字图层格式无效')
        tid = layer.get('track_id')
        if not isinstance(tid, str) or tid not in visible or tid in seen:
            raise ValueError('主体不存在或重复')
        label = layer.get('text')
        if not isinstance(label, str) or not 1 <= len(label.strip()) <= 40 or '\n' in label or '\r' in label:
            raise ValueError('每个主体请输入 1–40 个字的单行文字')
        angle = layer.get('angle', 270)
        if type(angle) not in (int, float) or not math.isfinite(angle) or not 0 <= angle < 360:
            raise ValueError('文字方向必须在 0–359° 之间')
        style = layer.get('style')
        validate_style(style)
        keyframes = validate_keyframes(layer.get('keyframes'), rows, tid, frame_count, width, height)
        seen.add(tid)
        result.append(dict(track_id=tid, text=label.strip(), angle=angle, style=style, keyframes=keyframes))
    return result


def render_video_multi(source: Path, timeline: Path, output: Path, layers: list[dict],
                       progress=None, max_side: int | None = 1080, repair_plan=None) -> dict:
    """Composite independent labels in list order, decoding and encoding only once."""
    rows = read_timeline(timeline)
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        cap.release()
        raise ValueError('无法读取原视频')
    fps = cap.get(cv2.CAP_PROP_FPS)
    source_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not fps or not source_w or not source_h or not count:
        cap.release()
        raise ValueError('视频帧率或尺寸无效')
    analysis_w, analysis_h = analysis_dimensions(source_w, source_h)
    out_w, out_h = output_dimensions(source_w, source_h, max_side)
    ref_w, ref_h = output_dimensions(source_w, source_h)
    xy_scale = (ref_w / analysis_w, ref_h / analysis_h)
    native_scale = (out_w / ref_w, out_h / ref_h)
    prepared = []
    try:
        if repair_plan:
            rows = resolve_repairs(rows, repair_plan, fps)['timeline']
        for layer in validate_layers(layers, rows, count, analysis_w, analysis_h):
            anchors = corrected_anchors(rows, layer['track_id'], layer['keyframes'])
            reference = make_panel(layer['text'], ref_w, ref_h, layer['style'])
            panel = reference if native_scale == (1., 1.) else make_panel(
                layer['text'], ref_w, ref_h, layer['style'], pixel_scale=native_scale)
            prepared.append((layer, anchors, [f for f, _ in anchors], panel, reference.shape[1::-1]))
    except Exception:
        cap.release()
        raise
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'), fps, (out_w, out_h))
    if not writer.isOpened():
        cap.release()
        writer.release()
        raise RuntimeError('无法创建 MP4 导出文件')
    drawn = 0
    counts = [0] * len(prepared)
    try:
        for index in range(count):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f'原视频在第 {index} 帧读取失败')
            if (out_w, out_h) != (source_w, source_h):
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            has_label = False
            for i, (layer, anchors, anchor_frames, panel, ref_size) in enumerate(prepared):
                box = box_at(anchors, anchor_frames, index)
                if box is not None:
                    left, top = panel_position(box, xy_scale, (ref_w, ref_h), ref_size, layer['angle'])
                    left = min(out_w - panel.shape[1], round(left * native_scale[0]))
                    top = min(out_h - panel.shape[0], round(top * native_scale[1]))
                    composite_panel(frame, panel, left, top)
                    counts[i] += 1
                    has_label = True
            drawn += int(has_label)
            writer.write(frame)
            if progress and (index % max(1, round(fps)) == 0 or index == count - 1):
                progress((index + 1) / count)
    finally:
        cap.release()
        writer.release()
    details = [dict(track_id=layer['track_id'], labeled_frames=n,
                    angle_degrees=layer['angle'], style=validate_style(layer['style']),
                    manual_keyframes=len(layer['keyframes']))
               for (layer, _, _, _, _), n in zip(prepared, counts)]
    return dict(frames=count, labeled_frames=drawn, fps=fps, width=out_w, height=out_h,
                has_audio=False, track_count=len(details), label_instances=sum(counts),
                tracks=details, manual_keyframes=sum(d['manual_keyframes'] for d in details),
                repair_merges=len((repair_plan or {}).get('merges', []))+sum(op['kind']=='merge' for op in (repair_plan or {}).get('operations', [])),
                repair_splits=sum(op['kind']=='split' for op in (repair_plan or {}).get('operations', [])),
                repair_reconnects=sum(op['kind']=='reconnect' for op in (repair_plan or {}).get('operations', [])),
                repair_gaps=len((repair_plan or {}).get('gaps', [])))


def render_video(source: Path, timeline: Path, output: Path, track_id: str,
                 text: str, progress=None, max_side: int = 1080,
                 angle: float = 270, style: dict | None = None,
                 keyframes: list[dict] | None = None) -> dict:
    """Compatibility wrapper for existing single-subject callers."""
    result = render_video_multi(source, timeline, output,
        [dict(track_id=track_id, text=text, angle=angle, style=style, keyframes=keyframes)],
        progress=progress, max_side=max_side)
    result.update(angle_degrees=angle, style=validate_style(style))
    return result
