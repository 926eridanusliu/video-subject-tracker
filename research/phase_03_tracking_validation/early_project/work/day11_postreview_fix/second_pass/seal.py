"""Seal the final second-pass regression, excluding development smoke runs."""
import hashlib,json
from pathlib import Path
here=Path(__file__).resolve().parent
files=[p for p in sorted((here/'regression_v4').rglob('*')) if p.is_file()]
for name in ('recommend_video_startup_v2.py','run_all.py','compare.py','make_report.py','README.md','REPORT.md','version_manifest.json','checkpoint_comparison.csv','comparison_summary.json','v04_false_track_origins.csv'):
 files.append(here/name)
files.extend(sorted(here.glob('compare_v*.jpg')))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
out={str(p.relative_to(here)):sha(p) for p in files}
(here/'artifact_hashes.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
print('sealed',len(out),'files')
