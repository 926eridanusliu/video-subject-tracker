"""User-confirmed, non-destructive trajectory repair.

The server resolves a small declarative plan against original online checkpoints.
No detector rerun, fabricated video frames, or automatic identity reassignment.
"""
from __future__ import annotations

import math
import re

MAX_MERGES = 100
MAX_SEGMENT_OPERATIONS = 100
MAX_GAP_EDITS = 200
MAX_INTERPOLATION_SECONDS = 3.0


def _track_ids(rows):
    return {tid for row in rows for tid in row['boxes']}


def _validate_plan(plan):
    if plan is None:
        return [], [], []
    if not isinstance(plan, dict) or set(plan) - {'merges', 'gaps', 'operations'}:
        raise ValueError('轨迹修复格式无效')
    merges, gaps = plan.get('merges', []), plan.get('gaps', [])
    if not isinstance(merges, list) or len(merges) > MAX_MERGES:
        raise ValueError(f'最多合并 {MAX_MERGES} 次')
    if not isinstance(gaps, list) or len(gaps) > MAX_GAP_EDITS:
        raise ValueError(f'最多修复 {MAX_GAP_EDITS} 个空白区间')
    operations = plan.get('operations', [])
    if not isinstance(operations, list) or len(operations) > MAX_SEGMENT_OPERATIONS:
        raise ValueError(f'最多进行 {MAX_SEGMENT_OPERATIONS} 次分段操作')
    return merges, gaps, operations


def resolve_repairs(rows, plan, fps):
    """Build an edited timeline and gap catalogue; never mutate original rows.

    Merges preserve the chosen ID, are ordered, and reject any co-visible
    checkpoints. A change of source ID hides the unobserved frames between the
    two fragment endpoints unless the user explicitly requests interpolation.
    Same-ID missing checkpoints retain original visibility by default; an
    explicit hide makes the entire in-between gap hidden.
    """
    merges, gap_edits, operations = _validate_plan(plan)
    if not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
        raise ValueError('视频帧率无效')
    result = [{**row, 'boxes': {tid: list(box) for tid, box in row['boxes'].items()}} for row in rows]
    origins = [{tid: tid for tid in row['boxes']} for row in rows]
    active = _track_ids(rows)
    # Keep raw provenance separate from edit lineage. A transfer boundary
    # must not interpolate across an identity switch merely because an ID
    # happened to originate from the same detector track.
    lineage = [{tid: tid for tid in row['boxes']} for row in rows]
    used = set(active)
    excluded = {tid: set() for tid in active}
    normalized_merges, normalized_operations = [], []

    def merge(keep, join):
        if not isinstance(keep, str) or not isinstance(join, str) or keep == join or keep not in active or join not in active:
            raise ValueError('请选择两条不同、尚未被合并的有效轨迹')
        if any(keep in row['boxes'] and join in row['boxes'] for row in result):
            raise ValueError('这两条轨迹曾同时可见，不能合并；请分别编辑')
        for row, source, group in zip(result, origins, lineage):
            if join in row['boxes']:
                row['boxes'][keep] = row['boxes'].pop(join)
                source[keep] = source.pop(join)
                group[keep] = group.pop(join)
        active.remove(join)
        excluded[keep].update(excluded.pop(join))
        excluded[keep].difference_update(i for i,row in enumerate(result) if keep in row['boxes'])

    for item in merges:
        if not isinstance(item, dict) or set(item) != {'keep', 'join'}:
            raise ValueError('合并轨迹格式无效')
        merge(item['keep'], item['join'])
        normalized_merges.append(dict(item))

    frame_index = {row['frame']: i for i, row in enumerate(result)}
    for index, item in enumerate(operations):
        if not isinstance(item, dict):
            raise ValueError('分段操作格式无效')
        kind = item.get('kind')
        if kind == 'merge':
            if set(item) != {'kind', 'keep', 'join'}:
                raise ValueError('合并轨迹格式无效')
            merge(item['keep'], item['join'])
        elif kind in ('split', 'reconnect'):
            if set(item) != {'kind','source','target','start_frame','end_frame'}:
                raise ValueError('分段操作格式无效')
            source, target, start, end = (item[k] for k in ('source','target','start_frame','end_frame'))
            if (not isinstance(source,str) or source not in active or
                not isinstance(target,str) or source == target or
                type(start) is not int or type(end) is not int or
                start not in frame_index or end not in frame_index or start > end):
                raise ValueError('请选择有效主体及首尾检查点')
            left, right = frame_index[start], frame_index[end]
            if source not in result[left]['boxes'] or source not in result[right]['boxes']:
                raise ValueError('分段首尾必须是源主体实际可见的检查点')
            if kind == 'split':
                if not re.fullmatch(r'S[0-9]{3,6}',target) or target in used:
                    raise ValueError('拆分编号无效或已使用')
                if not any(source in row['boxes'] for i,row in enumerate(result) if not left<=i<=right):
                    raise ValueError('请仅拆分部分轨迹；整个主体无需拆分')
                used.add(target)
                active.add(target)
                excluded[target] = set()
            else:
                if target not in active:
                    raise ValueError('重接目标必须是另一条有效轨迹')
                if any(target in row['boxes'] for row in result[left:right+1]):
                    raise ValueError('目标主体在所选区间已有框；不能覆盖或合并同时可见的主体')
            for i in range(left,right+1):
                boxes = result[i]['boxes']
                if source in boxes:
                    boxes[target] = boxes.pop(source)
                    origins[i][target] = origins[i].pop(source)
                    lineage[i][target] = (lineage[i].pop(source), index)
                    excluded[source].add(i)
                    excluded[target].discard(i)
            if not any(source in row['boxes'] for row in result):
                active.remove(source)
        else:
            raise ValueError('未知的分段操作')
        normalized_operations.append(dict(item))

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
                different_id = lineage[left][tid] != lineage[index][tid]
                if end > start + 1 and (index > left + 1 or different_id):
                    moved_away = any(left < i < index for i in excluded[tid])
                    catalogue[(tid, start, end)] = {
                        'track_id': tid, 'start_frame': start, 'end_frame': end,
                        'seconds': (end - start) / fps,
                        'missing_checkpoints': index - left - 1,
                        'source_before': origins[left][tid], 'source_after': source[tid],
                        'fillable': not moved_away and (end - start) / fps <= MAX_INTERPOLATION_SECONDS + 1e-9,
                        **({'blocked_reason': '该区间包含已转移给其他主体的检查点'} if moved_away else {}),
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
            raise ValueError(catalogue[key].get('blocked_reason') or f'仅允许两端相隔 {MAX_INTERPOLATION_SECONDS:g} 秒以内的短暂漏检插值')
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

    # A moved fragment ending before the next check point must not carry
    # its last box indefinitely. Bounded gaps are already governed above.
    for tid, idx in previous.items():
        if idx < len(result)-1 and isinstance(lineage[idx][tid], tuple):
            result[idx].setdefault('repair_hidden_after', []).append(tid)

    tracks = {}
    provenance = {}
    for row, source in zip(result, origins):
        for tid, raw in source.items():
            provenance.setdefault(tid, [])
            if raw not in provenance[tid]: provenance[tid].append(raw)
    for row in result:
        for tid in row['boxes']:
            tracks.setdefault(tid, {'id': tid, 'first_time': row['time'], 'points': 0,
                                    'members': ([tid]+[x for x in provenance[tid] if x != tid]) if tid in provenance[tid] else provenance[tid],
                                    'interpolated_points': 0})
            tracks[tid]['points'] += 1
            tracks[tid]['last_time'] = row['time']
            tracks[tid]['interpolated_points'] += int(tid in row.get('repair_interpolated', ()))

    normalized = {'merges': normalized_merges,
                    'gaps': [dict(track_id=k[0], start_frame=k[1], end_frame=k[2], mode=v)
                             for k, v in choices.items()]}
    if normalized_operations:
        normalized['operations'] = normalized_operations
    return {'timeline': result, 'tracks': list(tracks.values()),
            'gaps': list(catalogue.values()), 'repair_plan': normalized}
