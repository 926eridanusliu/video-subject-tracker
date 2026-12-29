"""Segment transfers: identity ownership, conflict checks and native rendering."""
import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from src.tracking.repair import resolve_repairs
from src.tracking.keyframes import corrected_anchors, box_at, validate_keyframes
try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None


def row(frame, **boxes):
    return dict(frame=frame, time=frame/10, decision='recommend', boxes=boxes)
A=[100,100,160,160]
B=[300,100,360,160]
C=[430,160,480,220]
def op(kind, source, target, start, end):
    return dict(kind=kind,source=source,target=target,start_frame=start,end_frame=end)
def plan(*ops, gaps=()):
    return dict(merges=[],gaps=list(gaps),operations=list(ops))
def at(rows,id,f,keys=()):
    a=corrected_anchors(rows,id,keys)
    return box_at(a,[x[0] for x in a],f)
def gap(id,a,b,mode='interpolate'):
    return dict(track_id=id,start_frame=a,end_frame=b,mode=mode)


class SegmentRepairTests(unittest.TestCase):
    def setUp(self):
        self.rows=[row(0,T001=A,T002=B,T003=C),
                   row(10,T001=A,T002=B,T003=C),
                   row(20,T002=A,T003=C),
                   row(30,T001=A,T002=B,T003=C),
                   row(40,T001=A,T002=B,T003=C)]
        self.split=op('split','T002','S001',20,20)
        self.reconnect=op('reconnect','S001','T001',20,20)

    def test_split_points_and_no_phantom_tail(self):
        raw=copy.deepcopy(self.rows)
        result=resolve_repairs(self.rows,plan(self.split),10)
        self.assertEqual(raw,self.rows)
        rows=result['timeline']
        self.assertEqual(rows[2]['boxes'],{'S001':A,'T003':C})
        self.assertEqual(at(rows,'S001',20),A)
        self.assertIsNone(at(rows,'S001',21))
        self.assertIsNone(at(rows,'T002',20))
        self.assertEqual(at(rows,'T002',30),B)
        self.assertEqual(result['tracks'][-1]['members'],['T002'])
        for i in range(41):
            self.assertEqual(at(rows,'T003',i),at(raw,'T003',i))
        self.assertFalse(next(g for g in result['gaps'] if g['track_id']=='T002')['fillable'])

    def test_reconnect_local_only_and_explicit_gap_repair(self):
        result=resolve_repairs(self.rows,plan(self.split,self.reconnect),10)
        rows=result['timeline']
        self.assertEqual(rows[2]['boxes'],{'T001':A,'T003':C})
        self.assertNotIn('S001',[t['id'] for t in result['tracks']])
        self.assertEqual(at(rows,'T002',10),B)
        self.assertEqual(at(rows,'T002',30),B)
        self.assertIsNone(at(rows,'T001',19))
        self.assertIsNone(at(rows,'T001',21))
        self.assertEqual(at(rows,'T001',20),A)
        filled=resolve_repairs(self.rows,plan(self.split,self.reconnect,gaps=[
            gap('T001',10,20),gap('T001',20,30)]),10)['timeline']
        self.assertTrue(all(at(filled,'T001',i)==A for i in range(41)))
        self.assertTrue(all(at(filled,'T002',i) is None for i in range(20,30)))
        edit=[dict(frame=20,box=[110,100,170,160])]
        self.assertEqual(validate_keyframes(edit,filled,'T001',41,640,360),edit)
        self.assertEqual(at(filled,'T001',20,edit),edit[0]['box'])
        self.assertEqual(at(filled,'T001',15,edit),[105,100,165,160])
        for i in range(41):
            self.assertEqual(at(filled,'T003',i),at(self.rows,'T003',i))

    def test_direct_reconnect_and_operation_order(self):
        direct=op('reconnect','T002','T001',20,20)
        result=resolve_repairs(self.rows,plan(direct),10)
        self.assertEqual(result['timeline'][2]['boxes'],{'T001':A,'T003':C})
        self.assertEqual(result,resolve_repairs(self.rows,result['repair_plan'],10))
        result=resolve_repairs(self.rows,plan(self.split,dict(kind='merge',keep='T001',join='S001')),10)
        self.assertEqual(result['timeline'][2]['boxes'],{'T001':A,'T003':C})
        self.assertNotIn('S001',[t['id'] for t in result['tracks']])
        # Reconnect the split back into the source, then split again with a fresh ID.
        reconnect=op('reconnect','S001','T002',20,20)
        result=resolve_repairs(self.rows,plan(self.split,reconnect,op('split','T002','S002',20,20)),10)
        self.assertEqual(result['timeline'][2]['boxes'],{'S002':A,'T003':C})

    def test_invalid_ranges_conflicts_and_duplicate_id(self):
        bad=[op('reconnect','T002','T001',10,20), # target already exists within range
             op('reconnect','T002','T003',20,20),
             op('split','T002','S001',0,40), # all points
             op('split','T001','S001',20,30), # absent start
             op('split','T002','S001',19,20),
             op('split','T002','S001',30,20),
             op('split','T002','T003',20,20),
             op('split','T002','S001',True,20)]
        for item in bad:
            with self.subTest(item=item),self.assertRaises(ValueError):
                resolve_repairs(self.rows,plan(item),10)
        # Can't reuse removed segment IDs or fill checkpoints given to another subject.
        with self.assertRaises(ValueError):
            resolve_repairs(self.rows,plan(self.split,self.reconnect,op('split','T002','S001',30,30)),10)
        with self.assertRaisesRegex(ValueError,'已转移'):
            resolve_repairs(self.rows,plan(self.split,gaps=[gap('T002',10,30)]),10)
        # Legacy full merge still blocked; partial transfer allowed.
        with self.assertRaisesRegex(ValueError,'同时可见'):
            resolve_repairs(self.rows,dict(merges=[dict(keep='T001',join='T002')],gaps=[]),10)

    def test_preview_export_coordinate_parity(self):
        import shutil,subprocess
        if not shutil.which('node'): self.skipTest('Node.js unavailable')
        rows=resolve_repairs(self.rows,plan(self.split,self.reconnect,gaps=[
            gap('T001',10,20),gap('T001',20,30)]),10)['timeline']
        edits=[dict(frame=20,box=[110,100,170,160])]
        expected={i:[at(rows,i,f,edits if i=='T001' else ()) for f in range(41)] for i in ('T001','T002','T003')}
        js="""require(process.argv[1]);const fs=require('fs'),p=JSON.parse(fs.readFileSync(0,'utf8'));
for(const id of Object.keys(p.expected)){
const a=KeyframeCorrections.merged(p.rows,id,id==='T001'?p.edits:[]);
const got=p.expected[id].map((_,i)=>KeyframeCorrections.at(a,i));
if(JSON.stringify(got)!==JSON.stringify(p.expected[id]))throw Error(id+' mismatch');
}"""
        root=Path(__file__).resolve().parents[1]
        subprocess.run(['node','-e',js,str(root/'app/frontend/corrections.js')],input=json.dumps(
            dict(rows=rows,edits=edits,expected=expected)),text=True,check=True)


@unittest.skipIf(cv2 is None,'OpenCV required')
class SegmentRenderTest(unittest.TestCase):
    def test_transfer_and_two_labels_pixel_visibility(self):
        from src.rendering.text_overlay import render_video_multi
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);source=p/'in.mp4';timeline=p/'timeline.csv';output=p/'out.mp4'
            w=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'mp4v'),10,(640,360))
            self.assertTrue(w.isOpened())
            for _ in range(41):w.write(np.full((360,640,3),30,np.uint8))
            w.release()
            raw=SegmentRepairTests();raw.setUp()
            with timeline.open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=['frame_index','time_s','read_status','error','online_track_ids','online_carry_track_ids','tracks_json','decision','preview_file'])
                writer.writeheader()
                for r in raw.rows:
                    writer.writerow(dict(frame_index=r['frame'],time_s=r['time'],read_status='ok',error='',
                      online_track_ids=';'.join(r['boxes']),online_carry_track_ids='',tracks_json=json.dumps(
                      [dict(track_id=i,visible=True,box_xyxy=b) for i,b in r['boxes'].items()]),decision='recommend',preview_file=''))
            repair=plan(raw.split,raw.reconnect,gaps=[gap('T001',10,20),gap('T001',20,30)])
            original=timeline.read_bytes()
            layers=[dict(track_id='T001',text='ONE',angle=270,style=dict(font_size=32,background_color='#FF0000',background_opacity=100)),
                    dict(track_id='T002',text='TWO',angle=270,style=dict(font_size=32,background_color='#00FF00',background_opacity=100))]
            result=render_video_multi(source,timeline,output,layers,repair_plan=repair)
            self.assertEqual(timeline.read_bytes(),original)
            self.assertEqual((result['frames'],result['repair_splits'],result['repair_reconnects']),(41,1,1))
            cap=cv2.VideoCapture(str(output))
            try:
                for f in range(41):
                    ok,img=cap.read();self.assertTrue(ok)
                    red=(img[:,:,2]>150)&(img[:,:,1]<80)&(img[:,:,0]<80)
                    green=(img[:,:,1]>150)&(img[:,:,2]<80)&(img[:,:,0]<80)
                    self.assertGreater(red.sum(),100,f)
                    self.assertEqual(bool(green.sum()>100),not 20<=f<30,f)
                self.assertFalse(cap.read()[0])
            finally:cap.release()
