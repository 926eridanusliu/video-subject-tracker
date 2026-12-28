"""Multi-subject compositing, visibility, style and legacy API regression."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from src.rendering.text_overlay import read_timeline, render_video_multi, render_video, validate_layers, make_panel, panel_position

class MultiRenderTest(unittest.TestCase):
    def test_composite(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp); source=d/'in.mp4'; timeline=d/'timeline.csv'; output=d/'out.mp4'
            w,h=640,360
            writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'mp4v'),10,(w,h))
            self.assertTrue(writer.isOpened())
            for _ in range(21):writer.write(np.full((h,w,3),30,np.uint8))
            writer.release()
            boxes={'T001':[100,100,160,160],'T002':[450,180,510,240]}
            times=[(0,boxes),(10,boxes),(15,{'T001':boxes['T001']}),(20,{'T001':boxes['T001']})]
            with timeline.open('w',newline='') as f:
                keys=['frame_index','time_s','read_status','error','online_track_ids','online_carry_track_ids','tracks_json','decision','preview_file']
                wr=csv.DictWriter(f,keys);wr.writeheader()
                for frame,b in times:
                    wr.writerow(dict(frame_index=frame,time_s=frame/10,read_status='ok',error='',online_track_ids=';'.join(b),
                        online_carry_track_ids='',tracks_json=json.dumps([dict(track_id=k,visible=True,box_xyxy=v)for k,v in b.items()]),decision='recommend',preview_file=''))
            a=dict(track_id='T001',text='A',angle=270,style=dict(font_size=32,background_color='#FF0000',background_opacity=100),keyframes=[dict(frame=10,box=[170,100,230,160])])
            b=dict(track_id='T002',text='B',angle=90,style=dict(font_size=48,background_color='#00FF00',background_opacity=100))
            r=render_video_multi(source,timeline,output,[a,b])
            self.assertEqual((r['track_count'],r['labeled_frames'],r['label_instances'],r['manual_keyframes']),(2,21,36,1))
            self.assertEqual([x['labeled_frames'] for x in r['tracks']],[21,15])
            cap=cv2.VideoCapture(str(output))
            for i in range(21):
                ok,img=cap.read();self.assertTrue(ok)
                red=(img[:,:,2]>150)&(img[:,:,1]<80)&(img[:,:,0]<80)
                green=(img[:,:,1]>150)&(img[:,:,2]<80)&(img[:,:,0]<80)
                self.assertGreater(red.sum(),100)
                self.assertEqual(bool(green.sum()>100),i<15)
                if i==10:self.assertGreater(float(np.where(red)[1].mean()),175)
            cap.release()
            rows=read_timeline(timeline)
            for invalid in ([a,a],[dict(a,track_id='missing')],[dict(a,text='')],[dict(a,angle=float('nan'))],[dict(b,keyframes=[dict(frame=16,box=[1,1,10,10])])]):
                with self.subTest(invalid=invalid),self.assertRaises(ValueError):
                    validate_layers(invalid,rows,21,w,h)
            legacy=render_video(source,timeline,d/'legacy.mp4','T001','A',angle=270,style=a['style'],keyframes=a['keyframes'])
            self.assertEqual((legacy['track_count'],legacy['labeled_frames'],legacy['angle_degrees']),(1,21,270))
if __name__=='__main__': unittest.main()
