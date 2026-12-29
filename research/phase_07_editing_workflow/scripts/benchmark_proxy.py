"""Local, sequential original-vs-proxy benchmark. Never uploads externally.

Run an already-started local server, then pass unmodified video file paths.
Use the same model, machine, and settings; reverse pair order on alternate
clips to reduce run-order bias. The JSON contains local session IDs and
measurements and belongs in data/, not the public repository.
"""
import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

def request(base, path, data=None, headers=None):
    req = urllib.request.Request(base + path, data=data, headers=headers or {})
    with urllib.request.urlopen(req, timeout=120) as response:
        return json.load(response)

def analyze(base, path, mode, version):
    start = time.perf_counter()
    data = path.read_bytes()
    job = request(base, '/api/upload', data, {
        'Content-Type': 'application/octet-stream',
        'X-File-Name': urllib.parse.quote(path.name),
        'X-Analysis-Mode': mode, 'X-Analysis-Version': version})
    job_id = job['job_id']
    print(f'{path.name} {mode} job={job_id}', flush=True)
    while True:
        result = request(base, '/api/status/' + job_id)
        if result['state'] in ('done', 'error'):
            break
        if time.perf_counter() - start > 1200:
            raise TimeoutError(job_id)
        time.sleep(.5)
    wall = round(time.perf_counter() - start, 3)
    if result['state'] != 'done':
        raise RuntimeError(result.get('error'))
    session = request(base, '/api/session/' + job_id)
    return dict(id=job_id, video=path.name, bytes=len(data), mode=mode, wall_seconds=wall,
                timings=result['timings'], proxy=result['proxy'], frames=session['frames'],
                dimensions=[session['width'],session['height']], fps=session['fps'],
                checkpoints=len(session['timeline']), tracks=len(session['tracks']))

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('videos', nargs='+', type=Path)
    p.add_argument('--base', default='http://127.0.0.1:8774')
    p.add_argument('--version', default='v41', choices=['v17','v41'])
    p.add_argument('--output', required=True, type=Path)
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    results=[]
    for i, path in enumerate(args.videos):
        for mode in (('original','proxy') if i%2==0 else ('proxy','original')):
            result=analyze(args.base,path,mode,args.version)
            results.append(result)
            args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_text(json.dumps(results,indent=2,ensure_ascii=False))
            print(json.dumps(result,ensure_ascii=False),flush=True)
