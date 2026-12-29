"""Conservative video proxy and shared image preprocessing.

The original file is never overwritten. Proxies are opt-in, and failure to
prove frame-index alignment means the caller must use the original video.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import cv2


def analysis_dimensions(width: int, height: int) -> tuple[int, int]:
    scale = min(1., 960 / max(width, height))
    return round(width * scale), round(height * scale)


def black_fraction(frame) -> float:
    # Equivalent to (frame.max(axis=2) < 8).mean() for uint8 BGR.
    return cv2.countNonZero(cv2.inRange(frame, (0, 0, 0), (7, 7, 7))) / (frame.shape[0] * frame.shape[1])


def _timestamp_ok(ts_ms: float, first_ms: float, index: int, fps: float) -> bool:
    # Media backends report rounded millisecond timestamps; never accept an
    # entire missing, extra, duplicated, or shifted frame.
    return math.isfinite(ts_ms) and abs(ts_ms - first_ms - index * 1000 / fps) <= max(.5, 50 / fps)


def _read_aligned(cap, count, fps, expected_size, consume=None):
    first = None
    for i in range(count):
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f'第 {i} 帧无法解码')
        if frame.shape[1::-1] != expected_size:
            raise ValueError('视频中途改变画幅')
        timestamp = cap.get(cv2.CAP_PROP_POS_MSEC)
        if first is None:
            first = timestamp
            if not math.isfinite(first) or abs(first) > max(.5, 50 / fps):
                raise ValueError('视频起始时间戳不为零')
        if not _timestamp_ok(timestamp, first, i, fps):
            raise ValueError('帧时间戳不是稳定的恒定帧率，或解码器无法提供时间戳')
        if consume is not None:
            consume(frame)
    if cap.read()[0]:
        raise ValueError('实际帧数超过声明帧数')


def prepare_proxy(source: Path, destination: Path, width: int, height: int,
                  frames: int, fps: float) -> dict:
    """Generate an experimental MPEG-4 proxy using the existing OpenCV stack.

    Verify both decoded streams' frame count, dimensions, and timestamp grid.
    The proxy deliberately uses the exact existing model input size. Codec
    compression can change pixels, so this is not a quality-equivalent mode.
    """
    start = time.perf_counter()
    size = analysis_dimensions(width, height)
    result = {'requested': 'proxy', 'used': 'original', 'width': size[0], 'height': size[1],
              'codec': 'mp4v', 'seconds': 0., 'bytes': 0}
    cap = writer = check = None
    temp = destination.with_name(destination.stem + '.partial.mp4')
    try:
        if (width, height) == size:
            raise ValueError('原片已经不大于分析尺寸，无需生成代理')
        if any(x < 2 or x % 2 for x in size):
            raise ValueError('分析尺寸不是偶数，避免改变坐标系')
        if not math.isfinite(fps) or fps <= 0 or frames < 2:
            raise ValueError('帧率或帧数无效')
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened() or cap.getBackendName() != 'FFMPEG':
            raise ValueError('当前解码后端不能可靠验证逐帧时间戳')
        if not math.isfinite(cap.get(cv2.CAP_PROP_ORIENTATION_META)) or cap.get(cv2.CAP_PROP_ORIENTATION_META) % 360:
            raise ValueError('存在旋转元数据，暂不生成代理')
        destination.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
        if not writer.isOpened():
            raise ValueError('本机无法创建代理编码')
        _read_aligned(cap, frames, fps, (width, height),
                      lambda frame: writer.write(cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)))
        writer.release()
        writer = None
        cap.release()
        cap = None
        check = cv2.VideoCapture(str(temp))
        if not check.isOpened() or check.getBackendName() != 'FFMPEG':
            raise ValueError('代理无法可靠解码')
        if (int(check.get(cv2.CAP_PROP_FRAME_COUNT)) != frames or
                abs(check.get(cv2.CAP_PROP_FPS) - fps) > 1e-5):
            raise ValueError('代理帧数或帧率与原片不同')
        _read_aligned(check, frames, fps, size)
        check.release()
        check = None
        temp.replace(destination)
        result.update(used='proxy', bytes=destination.stat().st_size)
    except (OSError, ValueError, cv2.error) as exc:
        result['reason'] = str(exc)
    finally:
        for obj in (cap, writer, check):
            if obj is not None:
                obj.release()
        temp.unlink(missing_ok=True)
        result['seconds'] = round(time.perf_counter() - start, 3)
    return result
