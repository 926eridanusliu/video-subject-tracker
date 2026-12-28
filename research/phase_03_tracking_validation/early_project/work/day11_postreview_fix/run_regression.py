"""Run the frozen postreview implementation on all five reviewed Day 11 videos."""
import hashlib,json,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parent
WORK=ROOT.parent
manifest=json.loads((WORK/'day11_holdout/pre_run_manifest.json').read_text())
script=ROOT/'recommend_video_fixed.py'
model=list((WORK/'day9_editorial').rglob('editorial_v1.pt'))[0]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
run={'created_at_utc':datetime.now(timezone.utc).isoformat(),
     'original_manifest_sha256':sha(WORK/'day11_holdout/pre_run_manifest.json'),
     'original_hash_index_sha256':sha(WORK/'day11_holdout/first_pass_artifact_hashes.json'),
     'fixed_script_sha256':sha(script),'model_sha256':sha(model),'inputs':{}}
for v in manifest['videos']:
 p=Path(v['source_path']); actual=sha(p)
 if actual!=v['sha256']:raise RuntimeError(f'Input changed: {p}')
 run['inputs'][v['unit_id']]={'path':str(p),'sha256':actual}
(ROOT/'regression_manifest.json').write_text(json.dumps(run,ensure_ascii=False,indent=2))
for v in manifest['videos']:
 unit=v['unit_id'];out=ROOT/'regression_v6'/unit
 cmd=[sys.executable,str(script),v['source_path'],'--output-dir',str(out)]
 print('RUN',unit,flush=True)
 with (ROOT/f'{unit}_runner.log').open('w') as log:
  result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
 print('DONE',unit,result.returncode,flush=True)
 if result.returncode:raise RuntimeError(f'{unit} failed, see {unit}_runner.log')
print('ALL DONE',flush=True)
