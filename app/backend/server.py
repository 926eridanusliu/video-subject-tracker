"""Local browser UI for video recommendation, multi-subject editing and text export."""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import cv2

from PIL import Image
from src.rendering.text_overlay import read_timeline, render_video_multi, make_panel, validate_layers, output_dimensions
from src.tracking.repair import resolve_repairs
from src.pipelines.media import analysis_dimensions, prepare_proxy


HERE = Path(__file__).resolve().parents[2]
DATA = HERE / 'data'
SCRIPT = HERE / 'src/pipelines/baseline.py'
EXPERIMENTAL_SCRIPT = HERE / 'src/pipelines/experimental.py'
STATIC = HERE / 'app/frontend'
MAX_UPLOAD = 300 * 1024 * 1024
jobs: dict[str, dict] = {}
guard = threading.Lock()
inference_queue = ThreadPoolExecutor(max_workers=1, thread_name_prefix='inference')
export_queue = ThreadPoolExecutor(max_workers=1, thread_name_prefix='export')


def experimental_models() -> tuple[Path, Path]:
    """Resolve local-only optional weights without making v17 depend on them."""
    mask = Path(os.environ.get('VIDEO_V41_MASK_MODEL',
                            str(Path.home() / 'Downloads' / 'maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth')))
    face = Path(os.environ.get('VIDEO_V41_FACE_MODEL',
                            str(Path.home() / 'Downloads' / 'face_detection_yunet_2023mar.onnx')))
    return mask.expanduser(), face.expanduser()


def experimental_ready() -> bool:
    mask, face = experimental_models()
    return (EXPERIMENTAL_SCRIPT.is_file() and (HERE / 'models' / 'editorial_v3_candidate.pt').is_file()
            and mask.is_file() and face.is_file())


def create_mov_preview(source: Path, output: Path, frames: int, fps: float,
                       width: int, height: int) -> dict:
    """Decode MOV to seekable JPEG frames; browsers need not support its codec."""
    scale = min(1., 960 / max(width, height))
    output_size = (round(width * scale), round(height * scale))
    stride = max(1, round(fps / 12))
    cap = cv2.VideoCapture(str(source))
    output.mkdir(parents=True, exist_ok=True)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError('无法读取 MOV 预览帧')
    written = 0
    try:
        for index in range(frames):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f'MOV 在第 {index} 帧解码失败')
            if index % stride != 0 and index != frames - 1:
                continue
            if (width, height) != output_size:
                frame = cv2.resize(frame, output_size, interpolation=cv2.INTER_AREA)
            if not cv2.imwrite(str(output / f'f{index:06d}.jpg'), frame,
                               [cv2.IMWRITE_JPEG_QUALITY, 84]):
                raise RuntimeError(f'MOV 预览帧 {index} 写入失败')
            written += 1
    except Exception:
        for path in output.glob('f*.jpg'):
            path.unlink()
        raise
    finally:
        cap.release()
    return {'stride': stride, 'count': written, 'fps': fps}


def save_manifest(job_id: str) -> None:
    with guard:
        job = jobs[job_id]
        data = {k: v for k, v in job.items() if k not in ('log',)}
    path = DATA / 'runs' / job_id / 'session.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def resume_sessions() -> None:
    for path in (DATA / 'runs').glob('*/session.json'):
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
            if data.get('state') == 'done' and Path(data['video']).is_file():
                jobs[data['id']] = data
        except (OSError, ValueError, KeyError):
            continue


def run_inference(job_id: str) -> None:
    with guard:
        job = jobs[job_id]
        job['state'] = 'running'
        video, output = Path(job['video']), DATA / 'runs' / job_id / 'inference'
        version = job.get('analysis_version', 'v17')
    started = time.perf_counter()
    try:
        input_video = video
        proxy_info = {'requested': 'original', 'used': 'original', 'seconds': 0., 'bytes': 0}
        if job.get('analysis_mode') == 'proxy':
            with guard:
                job['state'] = 'preparing_proxy'
            proxy_path = output.parent / 'analysis_proxy.mp4'
            proxy_info = prepare_proxy(video, proxy_path, job['width'], job['height'], job['frames'], job['fps'])
            if proxy_info['used'] == 'proxy':
                input_video = proxy_path
        with guard:
            job.update(state='running', proxy=proxy_info)
        inference_started = time.perf_counter()
        script = EXPERIMENTAL_SCRIPT if version == 'v41' else SCRIPT
        if not script.is_file():
            raise FileNotFoundError('找不到推理脚本')
        module = 'src.pipelines.experimental' if version == 'v41' else 'src.pipelines.baseline'
        command = [sys.executable, '-m', module, str(input_video), '--output-dir', str(output)]
        if version == 'v41':
            if not experimental_ready():
                raise FileNotFoundError('实验版所需模型文件不齐全')
            mask, face = experimental_models()
            command += ['--mask-model', str(mask), '--face-model', str(face)]
        env = os.environ.copy()
        if job.get('performance_mode') == 'fast':
            env.update(VIDEO_OPENCV_THREADS='1', VIDEO_REUSE_BACKBONE='1')
        else:
            env.update(VIDEO_OPENCV_THREADS='0', VIDEO_REUSE_BACKBONE='0')
        process = subprocess.Popen(command, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1, env=env)
        log = []
        assert process.stdout is not None
        for line in process.stdout:
            log.append(line)
            with guard:
                job['log'] = ''.join(log[-20:])
                if line.startswith('CHECKPOINT'):
                    job['checkpoints_seen'] += 1
        if process.wait() != 0:
            raise RuntimeError('推理失败：' + ''.join(log[-8:])[-1200:])
        analysis_seconds = round(time.perf_counter() - inference_started, 3)
        preview_started = time.perf_counter()
        rows = read_timeline(output / 'timeline.csv')
        if version == 'v41':
            config = json.loads((output / 'version_config.json').read_text(encoding='utf-8'))
            decoded_frames = int(config['source_frame_count'])
            if proxy_info['used'] == 'proxy' and decoded_frames != job['frames']:
                raise RuntimeError('代理分析帧数异常，无法保证导出对齐，请使用原片分析')
            if 0 < decoded_frames <= job['frames']:
                with guard:
                    job['frames'] = decoded_frames
        if any(row['decision'] == 'recommend' for row in rows) and not any(row['boxes'] for row in rows):
            raise RuntimeError('推荐时间线缺少可见轨迹')
        if video.suffix.lower() == '.mov':
            with guard:
                job['state'] = 'preparing_preview'
            preview = DATA / 'runs' / job_id / 'frames'
            info = create_mov_preview(input_video, preview, job['frames'], job['fps'], job['width'], job['height'])
            with guard:
                job['frame_preview'] = info
        with guard:
            job['state'] = 'done'
            job['checkpoints'] = len(rows)
            job['timings'] = {'proxy_seconds': proxy_info['seconds'], 'analysis_seconds': analysis_seconds,
                              'preview_seconds': round(time.perf_counter() - preview_started, 3),
                              'ready_seconds': round(time.perf_counter() - started, 3)}
        save_manifest(job_id)
    except Exception as exc:
        with guard:
            job['state'] = 'error'
            job['error'] = str(exc)
        save_manifest(job_id)


def run_export(export_id: str, session_id: str, layers: list[dict], repair_plan=None, quality='standard') -> None:
    with guard:
        job = jobs[export_id]
        job['state'] = 'running'
        source = Path(jobs[session_id]['video'])
        timeline = DATA / 'runs' / session_id / 'inference' / 'timeline.csv'
        output = DATA / 'runs' / session_id / f'export_{export_id}.mp4'
    started = time.perf_counter()
    try:
        def progress(value):
            with guard:
                job['progress'] = round(value, 3)
        result = render_video_multi(source, timeline, output, layers, progress=progress, repair_plan=repair_plan,
                                    max_side=None if quality == 'original' else 1080)
        result['export_seconds'] = round(time.perf_counter() - started, 3)
        result['export_quality'] = quality
        with guard:
            job.update(state='done', result=result, output=str(output), progress=1.)
    except Exception as exc:
        with guard:
            job.update(state='error', error=str(exc))


class Handler(BaseHTTPRequestHandler):
    server_version = 'VideoTextMVP/0.1'

    def json_response(self, value, status=200):
        content = json.dumps(value, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(content)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(content)

    def read_json(self, max_length=65536):
        length = int(self.headers.get('Content-Length', '0'))
        if length < 2 or length > max_length:
            raise ValueError('请求大小无效')
        return json.loads(self.rfile.read(length))

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            if path == '/api/upload':
                version = self.headers.get('X-Analysis-Version', 'v17')
                mode = self.headers.get('X-Analysis-Mode', 'original')
                if mode not in ('original', 'proxy'):
                    raise ValueError('未知的分析模式')
                performance = self.headers.get('X-Performance-Mode', 'standard')
                if performance not in ('standard', 'fast'):
                    raise ValueError('未知的执行模式')
                if performance == 'fast' and version != 'v41':
                    raise ValueError('实验加速目前只开放给 v41')
                if version not in ('v17', 'v41'):
                    return self.json_response({'error': '未知的分析版本'}, 400)
                if version == 'v41' and not experimental_ready():
                    return self.json_response({'error': '实验版模型文件不齐全，请选基础版或配置本机模型路径'}, 400)
                size = int(self.headers.get('Content-Length', '0'))
                if size < 1 or size > MAX_UPLOAD:
                    return self.json_response({'error': '请选择 300 MB 以内的 MP4 或 MOV 视频'}, 400)
                name = unquote(self.headers.get('X-File-Name', 'video.mp4'))
                suffix = Path(name).suffix.lower()
                if suffix not in ('.mp4', '.mov'):
                    return self.json_response({'error': '只支持 MP4 或 MOV 文件'}, 400)
                job_id = uuid.uuid4().hex[:12]
                dest = DATA / 'uploads' / f'{job_id}{suffix}'
                dest.parent.mkdir(parents=True, exist_ok=True)
                remaining = size
                with dest.open('xb') as stream:
                    while remaining:
                        block = self.rfile.read(min(1024 * 1024, remaining))
                        if not block:
                            raise ValueError('视频上传不完整')
                        stream.write(block)
                        remaining -= len(block)
                cap = cv2.VideoCapture(str(dest))
                frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cap.release()
                if not frames or not fps or not width or not height:
                    dest.unlink(missing_ok=True)
                    raise ValueError('视频无法读取，请换一个 MP4 或 MOV 文件')
                with guard:
                    jobs[job_id] = {'id': job_id, 'kind': 'inference', 'state': 'queued',
                                    'analysis_version': version, 'analysis_mode': mode, 'performance_mode': performance,
                                    'name': Path(name).name[:120], 'video': str(dest),
                                    'frames': frames, 'fps': fps, 'width': width, 'height': height,
                                    'checkpoints_seen': 0}
                inference_queue.submit(run_inference, job_id)
                return self.json_response({'job_id': job_id}, 202)
            if path == '/api/label-panel':
                request = self.read_json()
                session_id = str(request.get('session_id', ''))
                label = str(request.get('text', '')).strip()
                if not label or len(label) > 40 or '\n' in label or '\r' in label:
                    raise ValueError('请输入 1–40 个字的单行文字')
                with guard:
                    session = jobs.get(session_id)
                if not session or session['kind'] != 'inference' or session['state'] != 'done':
                    raise ValueError('请先完成视频分析')
                w, h = output_dimensions(session['width'], session['height'])
                panel = make_panel(label, w, h, request.get('style'))
                buf = io.BytesIO()
                Image.fromarray(panel).save(buf, format='PNG')
                return self.json_response({'png': base64.b64encode(buf.getvalue()).decode('ascii'),
                    'output_width': w, 'output_height': h,
                    'panel_width': panel.shape[1], 'panel_height': panel.shape[0]})
            if path in ('/api/track-repair', '/api/export'):
                request = self.read_json(max_length=1024 * 1024)
                if not isinstance(request, dict):
                    raise ValueError('请求格式无效')
                session_id = request.get('session_id', '')
                if not isinstance(session_id, str) or not re.fullmatch(r'[a-f0-9]{12}', session_id):
                    raise ValueError('请选择有效视频')
                with guard:
                    session = jobs.get(session_id)
                if not session or session['state'] != 'done' or session['kind'] != 'inference':
                    raise ValueError('请先完成视频分析')
                rows = read_timeline(DATA / 'runs' / session_id / 'inference' / 'timeline.csv')
                repaired = resolve_repairs(rows, request.get('repair_plan'), session['fps'])
                if path == '/api/track-repair':
                    return self.json_response(repaired)
                rows = repaired['timeline']
                aw, ah = analysis_dimensions(session['width'], session['height'])
                quality = request.get('export_quality', 'standard')
                if quality not in ('standard', 'original'):
                    raise ValueError('未知的导出分辨率')
                raw_layers = request.get('layers') if 'layers' in request else [request]
                layers = validate_layers(raw_layers, rows, session['frames'],
                    aw, ah)
                for layer in layers:
                    make_panel(layer['text'], *output_dimensions(session['width'], session['height']), layer['style'])
                export_id = uuid.uuid4().hex[:12]
                with guard:
                    jobs[export_id] = {'id': export_id, 'kind': 'export', 'state': 'queued',
                                       'progress': 0., 'session_id': session_id}
                export_queue.submit(run_export, export_id, session_id, layers, repaired['repair_plan'], quality)
                return self.json_response({'job_id': export_id}, 202)
            self.json_response({'error': '未知操作'}, 404)
        except (ValueError, json.JSONDecodeError) as exc:
            self.json_response({'error': str(exc)}, 400)
        except Exception as exc:
            self.json_response({'error': str(exc)}, 500)

    def send_file(self, file: Path, mime: str, download=False):
        if not file.is_file():
            return self.json_response({'error': '文件不存在'}, 404)
        total = file.stat().st_size
        start, end = 0, total - 1
        range_header = self.headers.get('Range', '')
        if range_header:
            match = re.fullmatch(r'bytes=(\d*)-(\d*)', range_header)
            if not match or (not match[1] and not match[2]):
                return self.json_response({'error': '无效的 Range'}, 416)
            if match[1]:
                start = int(match[1])
                end = min(end, int(match[2])) if match[2] else end
            else:
                start = max(0, total - int(match[2]))
            if start >= total or end < start:
                return self.json_response({'error': 'Range 超出文件'}, 416)
        self.send_response(206 if range_header else 200)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(end - start + 1))
        self.send_header('Accept-Ranges', 'bytes')
        if range_header:
            self.send_header('Content-Range', f'bytes {start}-{end}/{total}')
        if download:
            self.send_header('Content-Disposition', 'attachment; filename="text_follow.mp4"')
        self.end_headers()
        try:
            with file.open('rb') as stream:
                stream.seek(start)
                remaining = end - start + 1
                while remaining:
                    block = stream.read(min(1024 * 1024, remaining))
                    if not block:
                        break
                    self.wfile.write(block)
                    remaining -= len(block)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        path = urlparse(self.path).path
        try:
            if path == '/api/health':
                return self.json_response({'ready': SCRIPT.is_file(),
                                           'experimental_v41_ready': experimental_ready()})
            if path == '/api/demos':
                manifest = STATIC / 'demos.json'
                demos = json.loads(manifest.read_text(encoding='utf-8')) if manifest.is_file() else []
                with guard:
                    demos = [demo for demo in demos if jobs.get(demo['session_id'], {}).get('state') == 'done']
                return self.json_response(demos)
            if path.startswith('/api/demo-thumb/'):
                session_id = path.rsplit('/', 1)[-1]
                if not re.fullmatch(r'[a-f0-9]{12}', session_id):
                    return self.json_response({'error': '封面不存在'}, 404)
                with guard:
                    job = jobs.get(session_id, {})
                if job.get('state') != 'done':
                    return self.json_response({'error': '封面不存在'}, 404)
                return self.send_file(DATA / 'demo_thumbs' / f'{session_id}.jpg', 'image/jpeg')
            if path.startswith('/api/status/'):
                job_id = path.rsplit('/', 1)[-1]
                with guard:
                    job = jobs.get(job_id)
                    status = dict(job) if job else None
                if not status:
                    return self.json_response({'error': '任务不存在'}, 404)
                status.pop('video', None)
                status.pop('output', None)
                status.pop('log', None)
                if status['kind'] == 'export' and status['state'] == 'done':
                    status['download_url'] = f'/api/download/{job_id}'
                return self.json_response(status)
            if path.startswith('/api/session/'):
                session_id = path.rsplit('/', 1)[-1]
                with guard:
                    job = dict(jobs.get(session_id, {}))
                if job.get('kind') != 'inference' or job.get('state') != 'done':
                    return self.json_response({'error': '分析尚未完成'}, 404)
                rows = read_timeline(DATA / 'runs' / session_id / 'inference' / 'timeline.csv')
                repaired = resolve_repairs(rows, None, job['fps'])
                w, h = job['width'], job['height']
                aw, ah = analysis_dimensions(w, h)
                return self.json_response({'id': session_id, 'name': job['name'],
                                           'analysis_version': job.get('analysis_version', 'v17'),
                                           'fps': job['fps'], 'frames': job['frames'],
                                           'width': w, 'height': h, 'analysis_width': aw,
                                           'analysis_height': ah, **repaired,
                                           'analysis_mode': job.get('analysis_mode', 'original'),
                                           'performance_mode': job.get('performance_mode', 'standard'),
                                           'proxy': job.get('proxy'), 'timings': job.get('timings'),
                                           'export_sizes': {'standard': output_dimensions(w, h),
                                                            'original': output_dimensions(w, h, None)},
                                           'video_url': f'/api/preview-video/{session_id}' if job.get('proxy', {}).get('used') == 'proxy' and
                                           (DATA / 'runs' / session_id / 'analysis_proxy.mp4').is_file() else f'/api/video/{session_id}',
                                           'original_video_url': f'/api/video/{session_id}',
                                           'frame_preview': job.get('frame_preview')})
            if path.startswith('/api/frame/'):
                parts = path.split('/')
                if len(parts) != 5 or not re.fullmatch(r'[a-f0-9]{12}', parts[3]) or not parts[4].isdigit():
                    return self.json_response({'error': '预览帧不存在'}, 404)
                session_id, frame = parts[3], int(parts[4])
                with guard:
                    job = dict(jobs.get(session_id, {}))
                info = job.get('frame_preview')
                if not info or frame >= job['frames'] or (frame % info['stride'] and frame != job['frames'] - 1):
                    return self.json_response({'error': '预览帧不存在'}, 404)
                return self.send_file(DATA / 'runs' / session_id / 'frames' / f'f{frame:06d}.jpg', 'image/jpeg')
            if path.startswith(('/api/video/', '/api/preview-video/')):
                session_id = path.rsplit('/', 1)[-1]
                with guard:
                    job = dict(jobs.get(session_id, {}))
                if job.get('kind') != 'inference':
                    return self.json_response({'error': '视频不存在'}, 404)
                if job.get('frame_preview'):
                    return self.json_response({'error': 'MOV 使用逐帧预览'}, 404)
                if path.startswith('/api/preview-video/'):
                    if job.get('proxy', {}).get('used') != 'proxy':
                        return self.json_response({'error': '代理视频不存在'}, 404)
                    proxy = DATA / 'runs' / session_id / 'analysis_proxy.mp4'
                    if proxy.is_file():
                        return self.send_file(proxy, 'video/mp4')
                return self.send_file(Path(job['video']), 'video/mp4')
            if path.startswith('/api/download/'):
                export_id = path.rsplit('/', 1)[-1]
                with guard:
                    job = dict(jobs.get(export_id, {}))
                if job.get('kind') != 'export' or job.get('state') != 'done':
                    return self.json_response({'error': '导出尚未完成'}, 404)
                return self.send_file(Path(job['output']), 'video/mp4', download=True)
            if re.fullmatch(r'/demo/[a-f0-9]{12}', path):
                demo_id = path.rsplit('/', 1)[-1]
                manifest = STATIC / 'demos.json'
                demos = json.loads(manifest.read_text(encoding='utf-8')) if manifest.is_file() else []
                with guard:
                    available = jobs.get(demo_id, {}).get('state') == 'done'
                if not available or not any(demo['session_id'] == demo_id for demo in demos):
                    return self.json_response({'error': '案例不存在'}, 404)
                return self.send_file(STATIC / 'index.html', 'text/html; charset=utf-8')
            static = {'/': 'index.html', '/app.js': 'app.js', '/style.css': 'style.css', '/corrections.js': 'corrections.js'}
            if path in static:
                file = STATIC / static[path]
                return self.send_file(file, mimetypes.guess_type(file.name)[0] or 'text/plain')
            return self.json_response({'error': '路径不存在'}, 404)
        except Exception as exc:
            self.json_response({'error': str(exc)}, 500)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    if not SCRIPT.is_file():
        parser.error(f'找不到推理脚本：{SCRIPT}')
    resume_sessions()
    http = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print(f'打开 http://127.0.0.1:{http.server_port}', flush=True)
    try:
        http.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        http.server_close()


if __name__ == '__main__':
    main()
