"""Render immutable first pass beside the reviewed development replay."""
from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"first_blind_run_2026-12-14"
POINTS={"5380467":[0,96,120,240,311], "8487054":[0,150,250],
        "7889638":[0,75,175,400]}


def read(path):
    with path.open(newline="",encoding="utf-8") as stream:
        return {(r["video_id"],int(r["frame_index"])):r for r in csv.DictReader(stream)}


def panel(path, heading, lines):
    result=Image.new("RGB",(550,1050),(240,240,240))
    draw=ImageDraw.Draw(result)
    draw.text((10,8),heading,fill=(0,0,0))
    if path and path.is_file():
        im=Image.open(path).convert("RGB")
        im.thumbnail((540,960))
        result.paste(im,((550-im.width)//2,38))
    else:
        draw.text((30,360),"NO FIRST-PASS PREVIEW",fill=(150,40,20))
        draw.text((30,390),"Inference error; this is not source video.",fill=(150,40,20))
    for j,line in enumerate(lines):
        draw.text((10,1004+j*18),line[:75],fill=(0,0,0))
    return result


def main():
    old=read(OLD/"raw_first_pass_predictions.csv")
    new=read(HERE/"revised_predictions_v4.csv")
    out=HERE/"comparisons";out.mkdir(exist_ok=True)
    records=[]
    for vid,indices in POINTS.items():
        thumbs=[]
        for idx in indices:
            a,b=old[(vid,idx)],new[(vid,idx)]
            old_path=OLD/a["preview_file"] if a["preview_file"] else None
            new_path=HERE/b["preview_file"] if b["preview_file"] else None
            old_lines=["model: "+a["decision"]+" "+(a["recommended_candidate_ids"] or "-"),
                       "online: "+(a["online_recommended_candidate_ids"] or "-")]
            new_lines=["model: "+b["decision"]+" "+(b["recommended_candidate_ids"] or "-"),
                       "online: "+b["online_decision"]+" "+(b["online_recommended_candidate_ids"] or "-")]
            pair=Image.new("RGB",(1100,1050),"white")
            pair.paste(panel(old_path,f"FIRST PASS  {vid}  {a['time_s']}s",old_lines),(0,0))
            pair.paste(panel(new_path,f"REVISION  {vid}  {b['time_s']}s",new_lines),(550,0))
            name=f"{vid}_f{idx:06d}_old_new.jpg"
            pair.save(out/name,quality=90)
            thumb=pair.copy();thumb.thumbnail((440,420));thumbs.append(thumb)
            records.append({"video_id":vid,"frame_index":idx,"time_s":b["time_s"],
                            "old_model_decision":a["decision"],"old_model_ids":a["recommended_candidate_ids"],
                            "old_online_ids":a["online_recommended_candidate_ids"],
                            "new_model_decision":b["decision"],"new_model_ids":b["recommended_candidate_ids"],
                            "new_online_decision":b["online_decision"],
                            "new_online_ids":b["online_recommended_candidate_ids"],
                            "new_track_ids":b["active_track_ids"],
                            "old_error":a["error"],"new_error":b["error"],
                            "comparison_image":f"comparisons/{name}"})
        sheet=Image.new("RGB",(440*len(thumbs),420),"white")
        for k,thumb in enumerate(thumbs):sheet.paste(thumb,(440*k,0))
        sheet.save(out/f"{vid}_reviewed_points_contact.jpg",quality=90)
    with (HERE/"reviewed_points_comparison.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader();writer.writerows(records)


if __name__=="__main__":main()
