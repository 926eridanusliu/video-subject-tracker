import hashlib,json,shutil
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SOURCE=ROOT/'day11_blind_v8_2026-12-19'
OLD_SCRIPT=Path('<EARLY_PROJECT_ROOT>/work/day11_candidate_fix/recommend_video_v8.py')
NEW_SCRIPT=HERE/'recommend_video_v9.py'
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()

manifest={'stage':'before_day12_changes','frozen_v8_script_sha256':sha(OLD_SCRIPT),
          'v9_script_sha256':sha(NEW_SCRIPT),'units':[]}
for unit in sorted(SOURCE.glob('video_*')):
 name=unit.name.removeprefix('video_')
 config=json.loads((unit/'version_config.json').read_text())
 if config['entry_script_sha256']!=manifest['frozen_v8_script_sha256']:
  raise RuntimeError(f'Unexpected v8 script hash: {name}')
 video=Path(config['source_video'])
 video_hash=sha(video) if video.is_file() else None
 if video_hash!=config['source_sha256']:
  raise RuntimeError(f'Input missing or changed: {video}')
 target=HERE/'before'/name
 if target.exists():raise FileExistsError(target)
 shutil.copytree(unit,target)
 manifest['units'].append({'video_id':name,'video_path':str(video),'video_sha256':video_hash,
                           'before_path':str(target),'fps':config['source_fps'],
                           'frame_count':config['source_frame_count']})
files=sorted(p for p in (HERE/'before').rglob('*') if p.is_file())
manifest['before_artifacts_sha256']={str(p.relative_to(HERE)):sha(p) for p in files}
(HERE/'before_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
print('copied',len(files),'v8 files; frozen script',manifest['frozen_v8_script_sha256'])
