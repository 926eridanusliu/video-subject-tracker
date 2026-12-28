"""Compare immutable v6 regression to the cautious startup regression, without an accuracy metric."""
import csv,hashlib,json,math
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'regression_v6'
NEW=HERE/'regression_v4'
review={(r['video_id'],r['frame_index']):r for r in csv.DictReader((HERE.parent/'reviewed_checkpoints.csv').open())}
prior_seal=json.loads((HERE.parent/'regression_artifact_hashes.json').read_text())
for rel,h in prior_seal.items():
 p=HERE.parent/rel
 if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()!=h:raise RuntimeError(f'Prior regression seal failed: {rel}')
all_rows=[];summary={};font=ImageFont.load_default()
for unit in ('v01','v02','v03','v04','v05'):
 old=list(csv.DictReader((OLD/unit/'timeline.csv').open()))
 new=list(csv.DictReader((NEW/unit/'timeline.csv').open()))
 if [r['frame_index'] for r in old]!=[r['frame_index'] for r in new]:raise RuntimeError(f'Checkpoint mismatch {unit}')
 summary[unit]={'checkpoints':len(new),'v6_recommend_points':sum(r['decision']=='recommend' for r in old),
  'v2_recommend_points':sum(r['decision']=='recommend' for r in new),
  'v6_errors':sum(bool(r['error']) for r in old),'v2_errors':sum(bool(r['error']) for r in new),
  'v2_cautious_points':sum(r['startup_mode']=='cautious' for r in new),
  'v2_startup_rejection_points':sum(bool(r['startup_rejected_candidate_ids']) for r in new),
  'v2_carry_points':sum(bool(r['online_carry_track_ids']) for r in new)}
 tile_w,tile_h=510,230;cols=2
 sheet=Image.new('RGB',(tile_w*cols,tile_h*math.ceil(len(new)/cols)),(235,235,235));draw=ImageDraw.Draw(sheet)
 for j,(a,b) in enumerate(zip(old,new)):
  audit=review.get((unit,a['frame_index']),{})
  row={'video_id':unit,'time_s':a['time_s'],'frame_index':a['frame_index'],
   'review_status':audit.get('review_status','unreviewed'),'review_note':audit.get('review_note',''),
   'v6_decision':a['decision'],'v6_candidate_ids':a['online_recommended_candidate_ids'],
   'v6_track_ids':a['online_track_ids'],'v6_error':a['error'],
   'v2_decision':b['decision'],'v2_candidate_ids':b['online_recommended_candidate_ids'],
   'v2_track_ids':b['online_track_ids'],'v2_carry_track_ids':b['online_carry_track_ids'],
   'v2_hidden_track_ids':b['hidden_track_ids'],'v2_new_track_ids':b['new_track_ids_at_checkpoint'],
   'v2_startup_mode':b['startup_mode'],'v2_startup_rejected_ids':b['startup_rejected_candidate_ids'],
   'v2_decision_reason':b['decision_reason'],'v2_model_decision':b['model_decision'],
   'v2_model_selected_ids':b['model_selected_candidate_ids'],'v2_error':b['error']}
  all_rows.append(row)
  x=(j%cols)*tile_w;y=(j//cols)*tile_h
  draw.text((x+5,y+3),f"{unit} {a['time_s']}s  reviewed={row['review_status']}",fill=(0,0,0),font=font)
  for k,(source,r,label) in enumerate(((OLD,a,'V6'),(NEW,b,'V2'))):
   px=x+5+k*250;py=y+28;rel=r['preview_file'];path=source/unit/rel if rel else None
   if path and path.is_file():
    im=Image.open(path).convert('RGB');im.thumbnail((240,168));sheet.paste(im,(px+(240-im.width)//2,py+(168-im.height)//2))
   else:
    draw.rectangle((px,py,px+240,py+168),outline=(80,80,80),width=2)
    draw.text((px+8,py+72),'NO PREVIEW '+r['error'][:24],fill=(170,0,0),font=font)
   draw.text((px,py+173),f"{label} {r['decision']} #{r['online_recommended_candidate_ids']}",fill=(0,0,0),font=font)
 sheet.save(HERE/f'compare_{unit}.jpg',quality=88)
with (HERE/'checkpoint_comparison.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=list(all_rows[0]));w.writeheader();w.writerows(all_rows)
for name,lower,upper in [('0_9',0,9),('10_16',10,16),('17_46',17,46),('47_48',47,48)]:
 subset=[r for r in all_rows if r['video_id']=='v04' and lower<=round(float(r['time_s']))<=upper]
 summary['v04']['segment_'+name]={'checkpoints':len(subset),'v6_recommend_points':sum(r['v6_decision']=='recommend' for r in subset),'v2_recommend_points':sum(r['v2_decision']=='recommend' for r in subset)}
(HERE/'comparison_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print(json.dumps(summary,ensure_ascii=False,indent=2))
