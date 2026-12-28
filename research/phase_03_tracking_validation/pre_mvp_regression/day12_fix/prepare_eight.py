import hashlib,json,shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent
OLD=Path('<EARLY_PROJECT_ROOT>/work/day11_candidate_fix')
MANIFEST=json.loads((OLD/'regression_manifest_v8.json').read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
meta={'frozen_v8_script_sha256':sha(OLD/'recommend_video_v8.py'),'units':[]}
for u in MANIFEST['units']:
 unit=u['unit'];source=OLD/'after_v8'/unit;dest=HERE/'before_eight'/unit
 if not source.is_dir() or dest.exists():raise RuntimeError(unit)
 shutil.copytree(source,dest)
 meta['units'].append({'unit':unit,'video':u['video'],'video_sha256':u['video_sha256'],
                       'before':str(dest),'after':str(HERE/'after_eight'/unit)})
meta['before_artifacts_sha256']={str(p.relative_to(HERE)):sha(p) for p in sorted((HERE/'before_eight').rglob('*')) if p.is_file()}
(HERE/'before_eight_manifest.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
print('copied',len(meta['before_artifacts_sha256']),'frozen v8 artifacts')
