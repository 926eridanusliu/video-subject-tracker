import json,subprocess,sys,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
SCRIPT=HERE/'recommend_video_v12.py'
MANIFEST=json.loads((HERE/'before_manifest.json').read_text())
sha=hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
(HERE/'v12_run_manifest.json').write_text(json.dumps({'script_sha256':sha,'model_sha256':'5cc9150bff7c14f4edf661bc48695f6e2a6ce0e6dbcb145d5dee3d4d0d48ba22','units':MANIFEST['units']},ensure_ascii=False,indent=2))
for unit in MANIFEST['units']:
 vid=unit['video_id'];out=HERE/'probe_v12'/vid
 with (HERE/f'probe_v12_{vid}.log').open('w') as log:
  rc=subprocess.run([sys.executable,str(SCRIPT),unit['video_path'],'--output-dir',str(out)],stdout=log,stderr=subprocess.STDOUT).returncode
 print(vid,rc,flush=True)
 if rc:raise RuntimeError(vid)
