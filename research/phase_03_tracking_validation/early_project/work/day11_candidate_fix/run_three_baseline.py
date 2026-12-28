import hashlib,json,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
import cv2
ROOT=Path(__file__).resolve().parent
WORK=ROOT.parent
SCRIPT=WORK/'day11_postreview_fix/second_pass/recommend_video_startup_v2.py'
MODEL=next((WORK/'day9_editorial').rglob('editorial_v1.pt'))
VIDEOS=[next(Path('<DOWNLOADS>').glob(vid+'*.mp4')) for vid in ('12479390','17159696','13736948')]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
meta={'created_at_utc':datetime.now(timezone.utc).isoformat(),'stage':'before_candidate_change',
 'script_sha256':sha(SCRIPT),'model_sha256':sha(MODEL),'videos':[]}
for p in VIDEOS:
 c=cv2.VideoCapture(str(p));fps=c.get(cv2.CAP_PROP_FPS);n=int(c.get(cv2.CAP_PROP_FRAME_COUNT));c.release()
 meta['videos'].append({'video_id':p.name.split('_')[0],'path':str(p),'sha256':sha(p),'fps':fps,'frames':n,'duration_s':n/fps})
(ROOT/'baseline_manifest.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
for v in meta['videos']:
 unit=v['video_id'];out=ROOT/'before'/unit
 cmd=[sys.executable,str(SCRIPT),v['path'],'--output-dir',str(out)]
 print('RUN',unit,flush=True)
 with (ROOT/f'before_{unit}.log').open('w') as f:rc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT).returncode
 print('DONE',unit,rc,flush=True)
 if rc:raise RuntimeError(f'{unit} failed')
