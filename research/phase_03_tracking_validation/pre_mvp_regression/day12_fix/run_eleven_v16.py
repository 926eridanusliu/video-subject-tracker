import hashlib,json,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
SCRIPT=HERE/'recommend_video_v16.py'
THREE=json.loads((HERE/'before_manifest.json').read_text())['units']
EIGHT=json.loads((HERE/'before_eight_manifest.json').read_text())['units']
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
units=[]
for u in THREE:units.append({'unit':u['video_id'],'video':u['video_path'],'sha256':u['video_sha256'],'before':str(HERE/'before'/u['video_id'])})
for u in EIGHT:units.append({'unit':u['unit'],'video':u['video'],'sha256':u['video_sha256'],'before':u['before']})
units.sort(key=lambda u:(0 if u['unit']=='16755471' else 1 if u['unit']=='v01' else 2,u['unit']))
record={'script_sha256':sha(SCRIPT),'weight_sha256':'5cc9150bff7c14f4edf661bc48695f6e2a6ce0e6dbcb145d5dee3d4d0d48ba22','units':[]}
for u in units:
 video=Path(u['video'])
 if not video.is_file() or sha(video)!=u['sha256']:raise RuntimeError(f'changed input {video}')
 u['after']=str(HERE/'after_v16'/u['unit']);record['units'].append(u)
(HERE/'run_eleven_v16_manifest.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
for u in units:
 out=Path(u['after']);unit=u['unit']
 if out.exists() and any(out.iterdir()):
  print('EXISTS',unit,flush=True);continue
 with (HERE/f'after_v16_{unit}.log').open('w') as log:
  rc=subprocess.run([sys.executable,str(SCRIPT),u['video'],'--output-dir',str(out)],stdout=log,stderr=subprocess.STDOUT).returncode
 print(unit,rc,flush=True)
 if rc:raise RuntimeError(unit)
