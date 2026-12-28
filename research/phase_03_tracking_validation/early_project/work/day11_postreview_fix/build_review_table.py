"""Transcribe only explicit Day 11 user review into checkpoint-level regression notes."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT.parent / 'day11_holdout' / 'raw_runs'
review = {}
def mark(video, seconds, ids, note):
    for second in seconds:
        review[(video, second)] = (ids, note)
mark('v01', [0,17], '', 'missed moving subject; candidate/decision needs inspection')
mark('v01', [1,2,3,4,5,7,10,11,13,14,15,22,26,27], '1', 'reviewed subject')
mark('v01', [6], '2', 'reviewed subject')
mark('v01', [18], '', 'green box accepted; new left subject #2 also suitable')
mark('v01', [19,20], '1', 'left moving subject also suitable')
mark('v01', [16], '', 'green box accepted')
mark('v02', [0], '1;2;3', 'three separate cats')
mark('v02', [4,10], '1;2;3;4;5', 'five separate cats')
mark('v02', [15], '1;2;3;4', 'four separate cats; last frame duplicate #5')
mark('v02', [2], '', 'candidate #2 merges two rear cats; split proposal needed')
mark('v02', [7], '1;2', 'remove duplicate #4')
mark('v02', [11,12], '', 'foreground cat only tail visible; preserve identity until exit')
for s in range(11): mark('v03', [s], '', 'four flower heads suitable; upper middle lacks candidate')
mark('v04', range(0,10), '', 'distant boats do not merit recommendation')
mark('v04', range(10,17), '', 'prominent main boat should remain recommended')
mark('v04', range(17,47), '', 'no recommendation; 24.99 reef box is false')
mark('v04', [47,48], '', 'small edge boat does not merit recommendation')
mark('v05', [0,1,2], '1;2;3', '#4 is local duplicate of #3')
mark('v05', [3], '1;5', 'two subjects')
mark('v05', [4,5], '1', 'main surfer')
mark('v05', [6], '2', '#1 and #2 are alternate accurate boxes; show one, prefer complete #2')
mark('v05', [7], '', 'fully occluded; hide box, preserve internal identity')
mark('v05', [8], '', '7.920 s all-black readable end frame; zero recommendation')
rows=[]
for video in ('v01','v02','v03','v04','v05'):
    with (RAW/video/'timeline.csv').open(newline='', encoding='utf-8') as f:
        source=list(csv.DictReader(f))
    for row in source:
        second=round(float(row['time_s']))
        if video=='v02' and row['time_s']=='15.567': second=15
        if video=='v01' and row['time_s']=='27.010': second=-1
        ids,note=review.get((video,second),('', 'not explicitly reviewed'))
        rows.append({'video_id':video,'time_s':row['time_s'],'frame_index':row['frame_index'],
                     'review_status':'reviewed' if (video,second) in review else 'unreviewed',
                     'reviewed_candidate_ids_or_preference':ids,'review_note':note,
                     'raw_decision':row['decision'],'raw_online_candidate_ids':row['online_recommended_candidate_ids'],
                     'raw_error':row['error']})
with (ROOT/'reviewed_checkpoints.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print('rows',len(rows),'reviewed',sum(r['review_status']=='reviewed' for r in rows))
