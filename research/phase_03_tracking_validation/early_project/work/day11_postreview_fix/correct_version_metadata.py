"""Correct inherited Day 10 limitation text in new-run metadata only."""
import json
from datetime import datetime,timezone
from pathlib import Path
root=Path(__file__).resolve().parent/'regression_v6'
for unit in ('v01','v02','v03','v04','v05'):
 p=root/unit/'version_config.json';d=json.loads(p.read_text())
 old='MIL tracks can drift or remain active without a reliable candidate match; unmatched tracks are not online recommendations.'
 d['known_limits']=[x for x in d['known_limits'] if x!=old]
 d['known_limits'] += [
  'Unmatched tracks can be hidden internally for up to five checkpoints; hidden tracks do not occupy visible recommendation slots.',
  'One-checkpoint tracker carry can be visible only after geometry, color and frozen ROI feature checks; its box may still be wrong.',
  'The unchanged editorial model can start false recommendations after stale tracks release slots; see reviewed-video regression report.',
  'A fully black source frame forces a none decision and no visible tracks; a nonblack zero-candidate frame remains uncertain.'
 ]
 d['postreview_metadata_correction_utc']=datetime.now(timezone.utc).isoformat()
 d['postreview_metadata_correction']='Corrected inherited known_limits text after inference; rules, scores, CSVs, previews and logs unchanged.'
 p.write_text(json.dumps(d,ensure_ascii=False,indent=2))
print('metadata corrected for 5 new runs')
