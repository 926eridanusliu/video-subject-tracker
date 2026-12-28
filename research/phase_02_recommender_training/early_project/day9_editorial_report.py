"""Build per-case error diagnostics from saved outputs; no model fitting."""
import csv
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"work/day9_editorial"

def read(path):
    with path.open(newline="") as f:return list(csv.DictReader(f))

def main():
    pred=read(OUT/"case_predictions.csv")
    trace={r["case_id"]:r for r in read(OUT/"online_replay.csv")}
    rows=[]
    for r in pred:
        expected=set(filter(None,r["reviewed_positive_ids"].split(";")))
        got=set(filter(None,r["editorial_ids"].split(";")))
        if r["reviewed_case_label"]=="recommend":
            missing=expected-got; extra=got-expected
            reason=";".join(filter(None,["missed reviewed candidate" if missing else "",
                "additional unreviewed candidates: "+",".join(sorted(extra)) if extra else ""])) or "no candidate mismatch in training fit"
        else:
            reason="case branch matched training label" if r["editorial_branch"]==r["reviewed_case_label"] else "case branch mismatch"
        if r["case_id"]=="coffee_2s":reason+="; #3 is duplicate, not an independent object"
        if r["case_id"]=="small_animal_2s":reason+="; detection box misses subject; excluded from candidate negatives"
        if r["case_id"]=="4439948_4s":reason+="; tracking box IoU 0.119 vs later review box, same vessel visually"
        if r["case_id"]=="6945213_8s":reason+="; tracking box IoU 0.397; online replay also keeps hand/arm #1"
        tr=trace.get(r["case_id"],{})
        rows.append({"video_id":r["video_id"],"case_id":r["case_id"],"reviewed":r["reviewed_case_label"]+":"+r["reviewed_positive_ids"],
            "trained_model":r["editorial_branch"]+":"+r["editorial_ids"],"saliency_rank":r["saliency_ranking"],
            "day9_rule":r["day9_rule_status"]+":"+r["day9_rule_id"],"trained_rank":r["editorial_ranking"],
            "online_replay":tr.get("online_recommended_candidate_ids","not run"),"error_reason":reason})
    with (OUT/"case_diagnostics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(OUT/"case_diagnostics.csv")

if __name__=="__main__":main()
