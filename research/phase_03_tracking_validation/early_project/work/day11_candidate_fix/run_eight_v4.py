import hashlib, json, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
SCRIPT = HERE / 'recommend_video_v4.py'
OLD = WORK / 'day11_postreview_fix/second_pass/regression_v4'
MANIFEST = json.loads((WORK / 'day11_holdout/pre_run_manifest.json').read_text())

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()

units = [(v['unit_id'], Path(v['source_path']), v['sha256'], OLD / v['unit_id'])
         for v in MANIFEST['videos']]
for vid in ('12479390', '17159696', '13736948'):
    old_meta = next(v for v in json.loads((HERE/'baseline_manifest.json').read_text())['videos']
                    if v['video_id'] == vid)
    units.append((vid, Path(old_meta['path']), old_meta['sha256'], HERE/'before'/vid))

record = {'created_at_utc': datetime.now(timezone.utc).isoformat(),
          'stage': 'reviewed_video_regression', 'script_sha256': sha(SCRIPT),
          'weight_sha256': MANIFEST['model_and_code_sha256'][
              'work/day9_editorial/用所选项目新建的文件夹/editorial_v1.pt'],
          'units': []}
for unit, video, expected, baseline in units:
    actual = sha(video)
    if actual != expected:
        raise RuntimeError(f'Input hash changed for {unit}: {actual}')
    if not (baseline/'timeline.csv').is_file():
        raise RuntimeError(f'Missing sealed before timeline: {baseline}')
    record['units'].append({'unit': unit, 'video': str(video), 'video_sha256': actual,
                            'before': str(baseline), 'after': str(HERE/'after_v4'/unit)})
(HERE/'regression_manifest_v4.json').write_text(json.dumps(record, ensure_ascii=False, indent=2))
for item in record['units']:
    unit = item['unit']
    command = [sys.executable, str(SCRIPT), item['video'], '--output-dir', item['after']]
    with (HERE/f'after_v4_{unit}.log').open('w') as log:
        rc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
    print('DONE', unit, rc, flush=True)
    if rc:
        raise RuntimeError(f'Run failed: {unit}')
