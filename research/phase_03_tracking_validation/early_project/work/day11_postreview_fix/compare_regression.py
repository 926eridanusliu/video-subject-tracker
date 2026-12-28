"""Compare sealed first pass with reviewed-video regression; no accuracy metric."""
import csv,json,hashlib,math
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'day11_holdout'/'raw_runs'
NEW=ROOT/'regression_v6'
review={(r['video_id'],r['frame_index']):r for r in csv.DictReader((ROOT/'reviewed_checkpoints.csv').open())}
manifest=json.loads((ROOT.parent/'day11_holdout'/'first_pass_artifact_hashes.json').read_text())
for unit in manifest['units']:
 for rel,h in unit['files'].items():
  p=ROOT.parent/'day11_holdout'/rel
  if hashlib.sha256(p.read_bytes()).hexdigest()!=h:raise RuntimeError(f'First-pass seal failed: {rel}')
all_rows=[];stats={}
font=ImageFont.load_default()
for unit in ['v01','v02','v03','v04','v05']:
 old=list(csv.DictReader((OLD/unit/'timeline.csv').open()))
 new=list(csv.DictReader((NEW/unit/'timeline.csv').open()))
 if [r['frame_index'] for r in old]!=[r['frame_index'] for r in new]:
  raise RuntimeError(f'Checkpoint mismatch: {unit}')
 stats[unit]={'checkpoints':len(new),'old_errors':sum(bool(r['error']) for r in old),
              'new_errors':sum(bool(r['error']) for r in new),
              'old_recommend_points':sum(r['decision']=='recommend' for r in old),
              'new_recommend_points':sum(r['decision']=='recommend' for r in new),
              'new_carry_points':sum(bool(r['online_carry_track_ids']) for r in new),
              'new_hidden_points':sum(bool(r['hidden_track_ids']) for r in new),
              'new_retired_events':sum(len([x for x in r['retired_track_ids'].split(';') if x]) for r in new)}
 tile_w,tile_h=510,230
 columns=2 if unit=='v04' else 2
 sheet=Image.new('RGB',(tile_w*columns,tile_h*math.ceil(len(new)/columns)),(235,235,235))
 draw=ImageDraw.Draw(sheet)
 for j,(a,b) in enumerate(zip(old,new)):
  audit=review.get((unit,a['frame_index']),{})
  row={'video_id':unit,'time_s':a['time_s'],'frame_index':a['frame_index'],
       'review_status':audit.get('review_status','unreviewed'),
       'reviewed_candidate_ids_or_preference':audit.get('reviewed_candidate_ids_or_preference',''),
       'review_note':audit.get('review_note',''),
       'old_decision':a['decision'],'old_candidate_ids':a['online_recommended_candidate_ids'],
       'old_track_ids':a['online_track_ids'],'old_active_ids':a['active_track_ids'],
       'old_error':a['error'],'new_decision':b['decision'],
       'new_candidate_ids':b['online_recommended_candidate_ids'],
       'new_track_ids':b['online_track_ids'],'new_carry_ids':b['online_carry_track_ids'],
       'new_hidden_ids':b['hidden_track_ids'],'new_retired_ids':b['retired_track_ids'],
       'new_active_ids':b['active_track_ids'],'new_error':b['error'],
       'old_candidate_count':a['candidate_count'],'new_candidate_count':b['candidate_count']}
  all_rows.append(row)
  x=(j%columns)*tile_w;y=(j//columns)*tile_h
  draw.text((x+5,y+3),f"{unit} {a['time_s']}s  reviewed={row['review_status']}",fill=(0,0,0),font=font)
  for k,(source,r,label) in enumerate(((OLD,a,'OLD'),(NEW,b,'FIX'))):
   px=x+5+k*250;py=y+28
   rel=r['preview_file'];path=source/unit/rel if rel else None
   if path and path.is_file():
    im=Image.open(path).convert('RGB'); im.thumbnail((240,168))
    sheet.paste(im,(px+(240-im.width)//2,py+(168-im.height)//2))
   else:
    draw.rectangle((px,py,px+240,py+168),outline=(80,80,80),width=2)
    draw.text((px+8,py+72),'NO PREVIEW '+r['error'][:24],fill=(170,0,0),font=font)
   draw.text((px,py+173),f"{label} {r['decision']} #{r['online_recommended_candidate_ids']}",fill=(0,0,0),font=font)
 sheet.save(ROOT/f'compare_{unit}.jpg',quality=88)
with (ROOT/'checkpoint_comparison.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=list(all_rows[0]));w.writeheader();w.writerows(all_rows)
(ROOT/'regression_summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2))
print(json.dumps(stats,ensure_ascii=False,indent=2))
