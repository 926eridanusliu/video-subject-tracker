import hashlib,json,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
SCRIPT=HERE/'recommend_video_v11.py'
MANIFEST=json.loads((HERE/'before_eight_manifest.json').read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
code_hash=sha(SCRIPT)
record={'script_sha256':code_hash,'weight_sha256':'5cc9150bff7c14f4edf661bc48695f6e2a6ce0e6dbcb145d5dee3d4d0d48ba22','units':[]}
for u in MANIFEST['units']:
 video=Path(u['video'])
 if not video.is_file() or sha(video)!=u['video_sha256']:raise RuntimeError(f'changed input {video}')
 record['units'].append({'unit':u['unit'],'video':str(video),'sha256':u['video_sha256'],
                         'before':u['before'],'after':str(HERE/'after_eight_v11'/u['unit'])})
(HERE/'regression_eight_v11_manifest.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
for u in record['units']:
 out=Path(u['after']);unit=u['unit']
 with (HERE/f'after_eight_v11_{unit}.log').open('w') as log:
  rc=subprocess.run([sys.executable,str(SCRIPT),u['video'],'--output-dir',str(out)],stdout=log,stderr=subprocess.STDOUT).returncode
 print(unit,rc,flush=True)
 if rc:raise RuntimeError(unit)
