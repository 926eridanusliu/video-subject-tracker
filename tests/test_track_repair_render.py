"""Verify the real MP4 compositing path for repaired trajectories."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None


@unittest.skipIf(cv2 is None, 'OpenCV is required for MP4 rendering tests')
class RepairRenderTest(unittest.TestCase):
    def test_hidden_gap_and_continuous_repair(self):
        from src.rendering.text_overlay import render_video_multi

        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            source, timeline = root/'in.mp4',root/'timeline.csv'
            w,h,fps,count=640,360,10,41
            writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
            self.assertTrue(writer.isOpened())
            for _ in range(count):
                writer.write(np.full((h,w,3),30,np.uint8))
            writer.release()
            boxes=[(0,{'T001':[100,100,160,160]}),
                   (10,{'T001':[120,100,180,160]}),(20,{}),
                   (30,{'T002':[220,100,280,160]}),
                   (40,{'T002':[240,100,300,160]})]
            with timeline.open('w',newline='') as handle:
                wr=csv.DictWriter(handle,['frame_index','time_s','read_status','error','online_track_ids',
                    'online_carry_track_ids','tracks_json','decision','preview_file'])
                wr.writeheader()
                for frame,b in boxes:
                    wr.writerow(dict(frame_index=frame,time_s=frame/fps,read_status='ok',error='',
                        online_track_ids=';'.join(b),online_carry_track_ids='',
                        tracks_json=json.dumps([dict(track_id=k,visible=True,box_xyxy=v) for k,v in b.items()]),
                        decision='recommend',preview_file=''))
            layer=dict(track_id='T001',text='Player',angle=270,
                       style=dict(font_size=32,background_color='#FF0000',background_opacity=100),
                       keyframes=[dict(frame=30,box=[230,100,290,160])])
            for mode in ('hide','interpolate'):
                with self.subTest(mode=mode):
                    output=root/(mode+'.mp4')
                    repair={'merges':[dict(keep='T001',join='T002')],'gaps':[
                        dict(track_id='T001',start_frame=10,end_frame=30,mode=mode)]}
                    result=render_video_multi(source,timeline,output,[layer],repair_plan=repair)
                    expected=41 if mode=='interpolate' else 22
                    self.assertEqual((result['frames'],result['labeled_frames'],result['manual_keyframes'],
                                      result['repair_merges'],result['repair_gaps']),(41,expected,1,1,1))
                    cap=cv2.VideoCapture(str(output))
                    try:
                        for frame in range(count):
                            ok,img=cap.read();self.assertTrue(ok)
                            red=(img[:,:,2]>150)&(img[:,:,1]<80)&(img[:,:,0]<80)
                            self.assertEqual(bool(red.sum()>100),
                                             mode=='interpolate' or frame<=10 or frame>=30,
                                             f'{mode} frame {frame}')
                    finally:
                        cap.release()
