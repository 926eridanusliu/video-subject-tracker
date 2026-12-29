"""Compare visible boxes of original and proxy at paired checkpoint frames.

Not ground-truth accuracy. Track labels are run-specific, so compare spatial
overlaps first, and report ambiguous cross-run ID associations separately.
"""
from collections import defaultdict
from functools import lru_cache
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from src.rendering.text_overlay import read_timeline


def iou(a,b):
    ia=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-ia
    return ia/union if union>0 else 0.

def match(a,b,threshold=.5):
    aa,bb=list(a),list(b)
    @lru_cache(None)
    def solve(i,mask):
        if i==len(aa):return (0,0.,())
        best=solve(i+1,mask)
        for j in range(len(bb)):
            v=iou(a[aa[i]],b[bb[j]])
            if mask&(1<<j) or v<threshold:continue
            n,score,pairs=solve(i+1,mask|(1<<j))
            candidate=(n+1,score+v,((aa[i],bb[j],v),)+pairs)
            if candidate[:2]>best[:2]:best=candidate
        return best
    return solve(0,0)[2]

def compare(original,proxy):
    a={x['frame']:x for x in original};b={x['frame']:x for x in proxy}
    pairs=[];unmatched_a=unmatched_b=0; details=[]
    amap=defaultdict(set);bmap=defaultdict(set)
    for idx in sorted(set(a)&set(b)):
        aa,bb=a[idx]['boxes'],b[idx]['boxes'];m=match(aa,bb)
        ua=set(aa)-{x[0] for x in m};ub=set(bb)-{x[1] for x in m}
        pairs.extend(m);unmatched_a+=len(ua);unmatched_b+=len(ub)
        for x,y,v in m:amap[x].add(y);bmap[y].add(x)
        details.append(dict(frame=idx, original=len(aa),proxy=len(bb),matched=len(m),
                            unmatched_original=sorted(ua),unmatched_proxy=sorted(ub)))
    return dict(shared_checkpoints=len(details),different_checkpoint_frames=sorted(set(a)^set(b)),
                matched=len(pairs),unmatched_original=unmatched_a,unmatched_proxy=unmatched_b,
                mean_matched_iou=round(sum(x[2] for x in pairs)/len(pairs),4) if pairs else None,
                original_ids_matching_multiple_proxy_ids={k:sorted(v) for k,v in amap.items() if len(v)>1},
                proxy_ids_matching_multiple_original_ids={k:sorted(v) for k,v in bmap.items() if len(v)>1},checkpoints=details)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('benchmark',type=Path)
    args=p.parse_args()
    jobs=json.loads(args.benchmark.read_text())
    for name in dict.fromkeys(j['video'] for j in jobs):
        pair={j['mode']:j for j in jobs if j['video']==name}
        if set(pair)!= {'original','proxy'}:continue
        if pair['proxy']['proxy']['used']!='proxy':
            print(json.dumps(dict(video=name,comparison='fallback only'),ensure_ascii=False))
            continue
        def rows(mode):return read_timeline(ROOT/'data/runs'/pair[mode]['id']/'inference/timeline.csv')
        result=compare(rows('original'),rows('proxy'))
        print(json.dumps(dict(video=name,**result),ensure_ascii=False))
