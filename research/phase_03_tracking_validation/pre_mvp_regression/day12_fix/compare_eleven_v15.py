import csv,json,math
from collections import Counter
from pathlib import Path
from PIL import Image,ImageDraw

HERE=Path(__file__).resolve().parent
manifest=json.loads((HERE/'run_eleven_v15_manifest.json').read_text())
comparison=[];summary={}
for unit in manifest['units']:
 name=unit['unit'];before_dir=Path(unit['before']);after_dir=Path(unit['after'])
 before=list(csv.DictReader((before_dir/'timeline.csv').open()))
 after=list(csv.DictReader((after_dir/'timeline.csv').open()))
 if [r['frame_index'] for r in before]!=[r['frame_index'] for r in after]:raise RuntimeError(name)
 changes=[];errors=[];panels=[]
 for b,a in zip(before,after):
  row={'unit':name,'time_s':a['time_s'],'frame_index':a['frame_index'],
       'before_decision':b['decision'],'before_online_ids':b['online_recommended_candidate_ids'],
       'before_track_ids':b['online_track_ids'],'before_carry_ids':b['online_carry_track_ids'],
       'before_candidate_count':b['candidate_count'],'before_error':b['error'],
       'after_decision':a['decision'],'after_model_decision':a['model_decision'],
       'after_model_selected_ids':a['model_selected_candidate_ids'],
       'after_policy_selected_ids':a['policy_selected_candidate_ids'],
       'after_online_ids':a['online_recommended_candidate_ids'],
       'after_track_ids':a['online_track_ids'],'after_carry_ids':a['online_carry_track_ids'],
       'after_hidden_ids':a['hidden_track_ids'],'after_candidate_count':a['candidate_count'],
       'after_error':a['error'],
       'before_preview':str(before_dir/b['preview_file']) if b['preview_file'] else '',
       'after_preview':str(after_dir/a['preview_file']) if a['preview_file'] else ''}
  comparison.append(row)
  if (b['decision'],b['online_recommended_candidate_ids'])!=(a['decision'],a['online_recommended_candidate_ids']):changes.append(a['time_s'])
  if a['error'] or a['read_status']!='ok':errors.append([a['time_s'],a['error']])
  for state,record,directory in [('before',b,before_dir),('after',a,after_dir)]:
   tile=Image.new('RGB',(322,216),'white')
   if record['preview_file']:
    p=directory/record['preview_file']
    if p.is_file():
     image=Image.open(p).convert('RGB');image.thumbnail((320,188))
     tile.paste(image,((322-image.width)//2,24+(188-image.height)//2))
   ImageDraw.Draw(tile).text((5,5),f"{a['time_s']}s {state}: {record['decision']}",fill='black')
   panels.append(tile)
 summary[name]={'checkpoints':len(after),'before_decisions':dict(Counter(r['decision'] for r in before)),
                'after_decisions':dict(Counter(r['decision'] for r in after)),
                'changed_checkpoints':changes,'after_errors':errors}
 sheet=Image.new('RGB',(4*322,216*math.ceil(len(panels)/4)),'white')
 for i,panel in enumerate(panels):sheet.paste(panel,((i%4)*322,(i//4)*216))
 sheet.save(HERE/f'compare_v15_{name}.jpg',quality=84)
with (HERE/'checkpoint_comparison_v15.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=comparison[0]);w.writeheader();w.writerows(comparison)
(HERE/'comparison_summary_v15.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
