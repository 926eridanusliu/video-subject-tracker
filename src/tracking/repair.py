"""User-confirmed, non-destructive trajectory repair.

The server resolves a small declarative plan against original online checkpoints.
No detector rerun, fabricated video frames, or automatic identity reassignment.
"""
from __future__ import annotations

import math

MAX_MERGES = 100
MAX_GAP_EDITS = 200
MAX_INTERPOLATION_SECONDS = 3.0


def _track_ids(rows):
    return {tid for row in rows for tid in row['boxes']}


def _validate_plan(plan):
    if plan is None:
        return [], []
    if not isinstance(plan, dict) or set(plan) - {'merges', 'gaps'}:
        raise ValueError('轨迹修复格式无效')
    merges, gaps = plan.get('merges', []), plan.get('gaps', [])
    if not isinstance(merges, list) or len(merges) > MAX_MERGES:
        raise ValueError(f'最多合并 {MAX_MERGES} 次')
    if not isinstance(gaps, list) or len(gaps) > MAX_GAP_EDITS:
        raise ValueError(f'最多修复 {MAX_GAP_EDITS} 个空白区间')
    return merges, gaps


def resolve_repairs(rows, plan, fps):
    """Build an edited timeline and gap catalogue; never mutate original rows.

    Merges preserve the chosen ID, are ordered, and reject any co-visible
    checkpoints. A change of source ID hides the unobserved frames between the
    two fragment endpoints unless the user explicitly requests interpolation.
    Same-ID missing checkpoints retain original visibility by default; an
    explicit hide makes the entire in-between gap hidden.
    """
    merges, gap_edits = _validate_plan(plan)
    if not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
        raise ValueError('视频帧率无效')
    result = [{**row, 'boxes': {tid: list(box) for tid, box in row['boxes'].items()}} for row in rows]
    origins = [{tid: tid for tid in row['boxes']} for row in rows]
    active = _track_ids(rows)
    members = {tid: [tid] for tid in active}
    normalized_merges = []
    for item in merges:
        if not isinstance(item, dict) or set(item) != {'keep', 'join'}:
            raise ValueError('合并轨迹格式无效')
        keep, join = item['keep'], item['join']
        if not isinstance(keep, str) or not isinstance(join, str) or keep == join or keep not in active or join not in active:
            raise ValueError('请选择两条不同、尚未被合并的有效轨迹')
        if any(keep in row['boxes'] and join in row['boxes'] for row in result):
            raise ValueError('这两条轨迹曾同时可见，不能合并；请分别编辑')
        for row, source in zip(result, origins):
            if join in row['boxes']:
                row['boxes'][keep] = row['boxes'].pop(join)
                source[keep] = source.pop(join)
        active.remove(join)
        members[keep] += members.pop(join)
        normalized_merges.append({'keep': keep, 'join': join})

    # Catalogue only bounded gaps with evidence on both sides. Do not extend
    # tracks before first sight or after final sight. Source-ID changes can
    # have no explicit absent checkpoint yet still contain unobserved frames.
    catalogue = {}
    previous = {}
    for index, (row, source) in enumerate(zip(result, origins)):
        for tid in row['boxes']:
            if tid in previous:
                left = previous[tid]
                start, end = result[left]['frame'], row['frame']
                different_id = origins[left][tid] != source[tid]
                if end > start + 1 and (index > left + 1 or different_id):
                    catalogue[(tid, start, end)] = {
                        'track_id': tid, 'start_frame': start, 'end_frame': end,
                        'seconds': (end - start) / fps,
                        'missing_checkpoints': index - left - 1,
                        'source_before': origins[left][tid], 'source_after': source[tid],
                        'fillable': (end - start) / fps <= MAX_INTERPOLATION_SECONDS + 1e-9,
                        'default_mode': 'hide' if different_id else 'original',
                        'left': left, 'right': index,
                    }
            previous[tid] = index

    choices = {}
    for item in gap_edits:
        if not isinstance(item, dict) or set(item) != {'track_id', 'start_frame', 'end_frame', 'mode'}:
            raise ValueError('空白区间修复格式无效')
        tid, start, end, mode = (item[k] for k in ('track_id', 'start_frame', 'end_frame', 'mode'))
        if not isinstance(tid, str) or type(start) is not int or type(end) is not int or mode not in ('interpolate', 'hide'):
            raise ValueError('空白区间修复参数无效')
        key = (tid, start, end)
        if key not in catalogue or key in choices:
            raise ValueError('空白区间不存在、已变化或重复；请撤销相关修复后重试')
        if mode == 'interpolate' and not catalogue[key]['fillable']:
            raise ValueError(f'仅允许两端相隔 {MAX_INTERPOLATION_SECONDS:g} 秒以内的短暂漏检插值')
        choices[key] = mode

    for key, gap in catalogue.items():
        tid, start, end = key
        mode = choices.get(key, gap['default_mode'])
        left, right = gap.pop('left'), gap.pop('right')
        gap['mode'] = mode
        if mode == 'interpolate':
            first, last = result[left]['boxes'][tid], result[right]['boxes'][tid]
            for row in result[left+1:right]:
                ratio = (row['frame'] - start) / (end - start)
                row['boxes'][tid] = [a + (b - a) * ratio for a, b in zip(first, last)]
                row.setdefault('repair_interpolated', []).append(tid)
        elif mode == 'hide':
            # An extra absence anchor for this track only. Do not insert
            # global checkpoints that could change other tracks' keyframes.
            result[left].setdefault('repair_hidden_after', []).append(tid)

    tracks = {}
    for row in result:
        for tid in row['boxes']:
            tracks.setdefault(tid, {'id': tid, 'first_time': row['time'], 'points': 0,
                                    'members': members[tid], 'interpolated_points': 0})
            tracks[tid]['points'] += 1
            tracks[tid]['last_time'] = row['time']
            tracks[tid]['interpolated_points'] += int(tid in row.get('repair_interpolated', ()))

    return {'timeline': result, 'tracks': list(tracks.values()),
            'gaps': list(catalogue.values()),
            'repair_plan': {'merges': normalized_merges,
                            'gaps': [dict(track_id=k[0], start_frame=k[1], end_frame=k[2], mode=v)
                                     for k, v in choices.items()]}}
