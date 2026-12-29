"""Timing-grid and full-resolution rendering regressions on local codecs."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from src.pipelines.media import analysis_dimensions, black_fraction, prepare_proxy, _timestamp_ok
from src.rendering.text_overlay import render_video_multi, make_panel, output_dimensions


class MediaPerformanceTests(unittest.TestCase):
    def test_black_predicate_is_identical(self):
        rng = np.random.default_rng(281)
        for frame in (rng.integers(0, 20, (111, 99, 3), dtype=np.uint8),
                      np.full((4, 4, 3), 7, np.uint8), np.full((4, 4, 3), 8, np.uint8)):
            self.assertEqual(black_fraction(frame), float((frame.max(axis=2) < 8).mean()))

    def test_timestamp_grid_rejects_missing_and_vfr(self):
        self.assertTrue(_timestamp_ok(1001, 0, 30, 30))
        self.assertFalse(_timestamp_ok(0, 0, 1, 30))
        self.assertFalse(_timestamp_ok(1040, 0, 30, 30))
        self.assertFalse(_timestamp_ok(float('nan'), 0, 1, 30))

    def test_proxy_frames_and_safe_skip(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); source=root/'source.mp4'; proxy=root/'proxy.mp4'
            w,h,frames,fps=1920,1080,8,25.
            writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
            self.assertTrue(writer.isOpened())
            for i in range(frames):
                writer.write(np.full((h,w,3), 20+25*i, dtype=np.uint8))
            writer.release()
            cap=cv2.VideoCapture(str(source))
            backend=cap.getBackendName(); cap.release()
            result=prepare_proxy(source,proxy,w,h,frames,fps)
            if backend!='FFMPEG':
                self.assertEqual(result['used'],'original')
                self.assertFalse(proxy.exists())
                return
            self.assertEqual(result['used'],'proxy',result)
            self.assertEqual(analysis_dimensions(w,h),(960,540))
            cap=cv2.VideoCapture(str(proxy))
            for i in range(frames):
                ok,frame=cap.read()
                self.assertTrue(ok)
                self.assertEqual(frame.shape[:2],(540,960))
                self.assertLess(abs(float(frame.mean())-(20+25*i)),10)
            self.assertFalse(cap.read()[0]);cap.release()
            self.assertEqual(prepare_proxy(source,root/'bad.mp4',w,h,frames-1,fps)['used'],'original')
            self.assertFalse((root/'bad.mp4').exists())
            self.assertEqual(prepare_proxy(source,root/'small.mp4',960,540,frames,fps)['used'],'original')

    def test_native_full_detail_and_label_placement(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); source=root/'source.mp4'; timeline=root/'timeline.csv'
            w,h,frames,fps=1920,1080,8,25
            writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
            self.assertTrue(writer.isOpened())
            for i in range(frames):
                frame=np.full((h,w,3),30,np.uint8)
                frame[750:900,0:180,0]=220
                writer.write(frame)
            writer.release()
            fields=['frame_index','time_s','read_status','error','online_track_ids','online_carry_track_ids','tracks_json','decision','preview_file']
            with timeline.open('w',newline='') as f:
                wr=csv.DictWriter(f,fields); wr.writeheader()
                for i in (0,7):
                    tracks=[dict(track_id='T001',visible=True,box_xyxy=[320,180,440,310]),
                            dict(track_id='T002',visible=True,box_xyxy=[680,400,800,490])]
                    wr.writerow(dict(frame_index=i,time_s=i/fps,read_status='ok',error='',online_track_ids='T001;T002',
                        online_carry_track_ids='',tracks_json=json.dumps(tracks),decision='recommend',preview_file=''))
            style=dict(font_size=32,background_color='#FF0000',background_opacity=100)
            layers=[dict(track_id='T001',text='Alpha',angle=270,style=style,keyframes=[dict(frame=3,box=[350,180,470,310])]),
                    dict(track_id='T002',text='Beta',angle=270,style=dict(style,background_color='#00FF00'))]
            positions=[]
            for name,max_side in [('standard',1080),('native',None)]:
                path=root/(name+'.mp4')
                result=render_video_multi(source,timeline,path,layers,max_side=max_side)
                self.assertEqual((result['width'],result['height']),output_dimensions(w,h,max_side))
                self.assertEqual(result['frames'],frames)
                self.assertEqual(result['label_instances'],frames*2)
                self.assertEqual(result['manual_keyframes'],1)
                c=cv2.VideoCapture(str(path))
                self.assertAlmostEqual(c.get(cv2.CAP_PROP_FPS),fps)
                for i in range(frames):
                    ok,frame=c.read();self.assertTrue(ok)
                    if i==3:
                        red=(frame[:,:,2]>160)&(frame[:,:,0]<80)&(frame[:,:,1]<80)
                        ys,xs=np.nonzero(red);self.assertGreater(len(xs),100)
                        positions.append((xs.mean()/frame.shape[1],ys.mean()/frame.shape[0],
                                          (xs.max()-xs.min()+1)/frame.shape[1]))
                self.assertFalse(c.read()[0]);c.release()
            np.testing.assert_allclose(positions[0],positions[1],atol=.004)
            ref=make_panel('Alpha',*output_dimensions(w,h),style)
            native=make_panel('Alpha',*output_dimensions(w,h),style,pixel_scale=(w/1080,h/608))
            self.assertGreater(native.shape[0],ref.shape[0])
