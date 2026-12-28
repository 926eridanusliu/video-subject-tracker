"""Run the frozen startup/display revision on the five reviewed complete videos."""
import hashlib,json,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
HERE=Path(__file__).resolve().parent
WORK=HERE.parent.parent
manifest=json.loads((WORK/'day11_holdout/pre_run_manifest.json').read_text())
script=HERE/'recommend_video_startup_v2.py'
model=list((WORK/'day9_editorial').rglob('editorial_v1.pt'))[0]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
run={'created_at_utc':datetime.now(timezone.utc).isoformat(),
 'base_regression_manifest_sha256':sha(WORK/'day11_postreview_fix/regression_manifest.json'),
 'first_pass_hash_index_sha256':sha(WORK/'day11_holdout/first_pass_artifact_hashes.json'),
 'prior_script_sha256':sha(WORK/'day11_postreview_fix/recommend_video_fixed.py'),
 'new_script_sha256':sha(script),'model_sha256':sha(model),'inputs':{}}
for v in manifest['videos']:
 p=Path(v['source_path']);h=sha(p)
 if h!=v['sha256']:raise RuntimeError(f'Input changed: {p}')
 run['inputs'][v['unit_id']]={'path':str(p),'sha256':h}
(HERE/'version_manifest.json').write_text(json.dumps(run,ensure_ascii=False,indent=2))
for v in manifest['videos']:
 unit=v['unit_id'];out=HERE/'regression_v4'/unit
 cmd=[sys.executable,str(script),v['source_path'],'--output-dir',str(out)]
 print('RUN',unit,flush=True)
 with (HERE/f'{unit}_runner.log').open('w') as log:
  result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
 print('DONE',unit,result.returncode,flush=True)
 if result.returncode:raise RuntimeError(f'{unit} failed; see runner log')
print('ALL DONE',flush=True)
