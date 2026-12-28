"""Non-destructive manual keyframes for a previously recommended trajectory.

Coordinates are the model's analysis-space pixels. The automatic timeline remains
unchanged. A manual anchor replaces or inserts one checkpoint; between visible
anchors we interpolate exactly as for the original model. Visibility is never
created by an edit, and unrelated tracks are untouched.
"""
from __future__ import annotations
import bisect
import math

MAX_KEYFRAMES = 200


def track_anchors(rows, track_id):
    anchors = {}
    for row in rows:
        frame = row['frame']
        # A generated checkpoint is an editor visibility entry, not a fixed
        # observation. Interpolate from real/corrected endpoints instead.
        if track_id in row.get('repair_interpolated', ()):
            continue
        anchors[frame] = row['boxes'].get(track_id)
        if track_id in row.get('repair_hidden_after', ()):
            anchors[frame + 1] = None
    return sorted(anchors.items())


def box_at(anchors, frames, frame):
    index = bisect.bisect_right(frames, frame) - 1
    if index < 0 or anchors[index][1] is None:
        return None
    f, box = anchors[index]
    if index + 1 == len(anchors):
        return box if frame == f else None
    next_frame, next_box = anchors[index + 1]
    if next_box is None:
        return box
    ratio = (frame - f) / (next_frame - f)
    return [a + (b - a) * ratio for a, b in zip(box, next_box)]


def validate_keyframes(value, rows, track_id, frame_count, width, height):
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > MAX_KEYFRAMES:
        raise ValueError(f'关键帧必须是列表且最多 {MAX_KEYFRAMES} 个')
    anchors = track_anchors(rows, track_id)
    frames = [f for f, _ in anchors]
    seen, result = set(), []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError('关键帧格式无效')
        frame, box = item.get('frame'), item.get('box')
        if type(frame) is not int or not 0 <= frame < frame_count or frame in seen:
            raise ValueError('关键帧编号无效或重复')
        if box_at(anchors, frames, frame) is None:
            raise ValueError('不能在主体未推荐或不可见的时刻修正既有轨迹')
        if not isinstance(box, list) or len(box) != 4 or any(
            type(v) not in (int, float) or not math.isfinite(v) for v in box
        ):
            raise ValueError('关键帧坐标无效')
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
                and x2 - x1 >= 1 and y2 - y1 >= 1):
            raise ValueError('关键帧框必须位于画面内且具有有效面积')
        seen.add(frame)
        result.append({'frame': frame, 'box': [float(v) for v in box]})
    return sorted(result, key=lambda item: item['frame'])


def corrected_anchors(rows, track_id, keyframes=()):
    anchors = dict(track_anchors(rows, track_id))
    for item in keyframes:
        anchors[item['frame']] = item['box']
    return sorted(anchors.items())
