"""Hash released regression artifacts after all five runs and report are complete."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
files=[]
for p in sorted((root/'regression_v6').rglob('*')):
 if p.is_file():files.append(p)
for name in ('recommend_video_fixed.py','regression_manifest.json','checkpoint_comparison.csv','reviewed_checkpoints.csv','regression_summary.json','REPORT.md','README.md','REVIEW_SOURCE.md','run_regression.py','compare_regression.py','make_report.py','correct_version_metadata.py'):
 files.append(root/name)
for p in sorted(root.glob('compare_v*.jpg')):files.append(p)
out={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
(root/'regression_artifact_hashes.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
print('sealed',len(out),'files')
