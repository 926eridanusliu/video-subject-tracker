import csv, json, math
from collections import Counter
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

HERE = Path(__file__).resolve().parent
units = json.loads((HERE/'regression_manifest_v8.json').read_text())['units']
comparison = []
summary = {}
for unit in units:
    name = unit['unit']
    before_dir, after_dir = Path(unit['before']), Path(unit['after'])
    before = list(csv.DictReader((before_dir/'timeline.csv').open()))
    after = list(csv.DictReader((after_dir/'timeline.csv').open()))
    if [r['frame_index'] for r in before] != [r['frame_index'] for r in after]:
        raise RuntimeError(f'Checkpoint mismatch: {name}')
    changed = []
    errors = []
    for b, a in zip(before, after):
        row = {'unit': name, 'time_s': a['time_s'], 'frame_index': a['frame_index'],
               'before_decision': b['decision'], 'before_online_ids': b['online_recommended_candidate_ids'],
               'before_track_ids': b['online_track_ids'], 'before_candidate_count': b['candidate_count'],
               'before_error': b['error'], 'after_decision': a['decision'],
               'after_model_decision': a['model_decision'],
               'after_model_selected_ids': a['model_selected_candidate_ids'],
               'after_policy_selected_ids': a.get('policy_selected_candidate_ids',''),
               'after_online_ids': a['online_recommended_candidate_ids'],
               'after_track_ids': a['online_track_ids'], 'after_candidate_count': a['candidate_count'],
               'after_error': a['error'],
               'before_preview': str(before_dir/b['preview_file']) if b['preview_file'] else '',
               'after_preview': str(after_dir/a['preview_file']) if a['preview_file'] else ''}
        comparison.append(row)
        if (b['decision'], b['online_recommended_candidate_ids']) != (a['decision'], a['online_recommended_candidate_ids']):
            changed.append(a['time_s'])
        if a['error'] or a['read_status'] != 'ok': errors.append((a['time_s'], a['error']))
    segment = {}
    if name == 'v04':
        for label, lo, hi in [('0_9',0,9),('10_16',10,16),('17_46',17,46),('47_48',47,48)]:
            pairs = [(b,a) for b,a in zip(before,after) if lo <= round(float(a['time_s'])) <= hi]
            segment[label] = {'checkpoints':len(pairs),
                'before_recommend':sum(b['decision']=='recommend' for b,a in pairs),
                'after_recommend':sum(a['decision']=='recommend' for b,a in pairs)}
    summary[name] = {'checkpoints':len(after), 'before_decisions':dict(Counter(r['decision'] for r in before)),
                     'after_decisions':dict(Counter(r['decision'] for r in after)),
                     'changed_checkpoints':changed, 'after_errors':errors, 'segments':segment}
    panels=[]
    for b,a in zip(before,after):
        for path,stage in [(before_dir/b['preview_file'] if b['preview_file'] else None,'before'),
                           (after_dir/a['preview_file'] if a['preview_file'] else None,'after')]:
            tile=Image.new('RGB',(322,216),'white')
            if path and path.is_file():
                image=Image.open(path).convert('RGB')
                image.thumbnail((320,188))
                tile.paste(image,((322-image.width)//2,24+(188-image.height)//2))
            ImageDraw.Draw(tile).text((5,5),f"{a['time_s']}s {stage}: {(b if stage=='before' else a)['decision']}",fill='black')
            panels.append(tile)
    cols=4
    sheet=Image.new('RGB',(322*cols,216*math.ceil(len(panels)/cols)),'white')
    for i,panel in enumerate(panels):sheet.paste(panel,((i%cols)*322,(i//cols)*216))
    sheet.save(HERE/f'compare_v8_{name}.jpg',quality=84)

with (HERE/'checkpoint_comparison_v8.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=comparison[0]);writer.writeheader();writer.writerows(comparison)
(HERE/'comparison_summary_v8.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
