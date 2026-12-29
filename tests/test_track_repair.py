"""Regression tests for user-confirmed trajectory repair (no model dependency)."""
import copy
import json
import shutil
import subprocess
import unittest
from pathlib import Path

from src.tracking.keyframes import box_at, corrected_anchors, track_anchors, validate_keyframes
from src.tracking.repair import resolve_repairs

FPS = 10
A, B, C = 'T001', 'T002', 'T003'
BOX = [10, 20, 30, 50]
NEXT = [40, 50, 60, 80]
OTHER = [120, 20, 150, 80]


def row(frame, **boxes):
    return {'frame': frame, 'time': frame / FPS, 'decision': 'recommend', 'boxes': boxes}


def plan(merges=(), gaps=()):
    return {'merges': [{'keep': keep, 'join': join} for keep, join in merges],
            'gaps': [{'track_id': tid, 'start_frame': s, 'end_frame': e, 'mode': mode}
                     for tid, s, e, mode in gaps]}


def at(rows, tid, frame, edits=()):
    anchors = corrected_anchors(rows, tid, edits)
    return box_at(anchors, [f for f, _ in anchors], frame)


class TrackRepairTests(unittest.TestCase):
    def setUp(self):
        self.rows = [row(0, T001=BOX, T003=OTHER), row(10, T001=BOX, T003=OTHER),
                     row(20, T003=OTHER), row(30, T002=NEXT, T003=OTHER),
                     row(40, T002=NEXT, T003=OTHER)]

    def test_merge_default_hides_and_resumes_canonical_identity(self):
        original = copy.deepcopy(self.rows)
        result = resolve_repairs(self.rows, plan([(A, B)]), FPS)
        repaired = result['timeline']
        self.assertEqual(original, self.rows)
        self.assertEqual([t['id'] for t in result['tracks']], [A, C])
        self.assertEqual(result['tracks'][0]['members'], [A, B])
        self.assertEqual(at(repaired, A, 10), BOX)
        self.assertIsNone(at(repaired, A, 11))
        self.assertIsNone(at(repaired, A, 29))
        self.assertEqual(at(repaired, A, 30), NEXT)
        self.assertIsNone(at(repaired, B, 30))
        for frame in range(41):
            self.assertEqual(at(repaired, C, frame), at(self.rows, C, frame))
        self.assertEqual(result['gaps'][0]['mode'], 'hide')

    def test_reverse_primary_identity(self):
        repaired = resolve_repairs(self.rows, plan([(B, A)]), FPS)
        self.assertEqual(at(repaired['timeline'], B, 0), BOX)
        self.assertEqual(at(repaired['timeline'], B, 30), NEXT)
        self.assertIsNone(at(repaired['timeline'], A, 0))

    def test_interpolation_and_keyframe(self):
        repaired = resolve_repairs(self.rows, plan([(A, B)], [(A, 10, 30, 'interpolate')]), FPS)
        rows = repaired['timeline']
        self.assertEqual(at(rows, A, 20), [25, 35, 45, 65])
        self.assertEqual(at(rows, A, 15), [17.5, 27.5, 37.5, 57.5])
        manual = [{'frame': 20, 'box': [23, 34, 47, 66]}]
        self.assertEqual(validate_keyframes(manual, rows, A, 41, 200, 100), manual)
        self.assertEqual(at(rows, A, 20, manual), manual[0]['box'])
        self.assertEqual(at(rows, A, 30, manual), NEXT)
        adjusted=[{'frame':10,'box':[12,24,32,54]}]
        self.assertEqual(at(rows,A,20,adjusted),[26,37,46,67])
        self.assertEqual(repaired['tracks'][0]['interpolated_points'],1)
        # Restoring default must hide, not alter the original inference.
        hidden = resolve_repairs(self.rows, plan([(A, B)]), FPS)['timeline']
        with self.assertRaises(ValueError):
            validate_keyframes(manual, hidden, A, 41, 200, 100)

    def test_same_id_gap_explicit_hide_and_interpolate(self):
        rows = [row(0,T001=BOX),row(10),row(20,T001=NEXT),row(30,T001=NEXT)]
        original = resolve_repairs(rows, None, FPS)
        self.assertEqual(original['timeline'], rows)
        self.assertEqual(original['gaps'][0]['mode'], 'original')
        self.assertIsNone(at(original['timeline'], A, 10))
        hidden = resolve_repairs(rows, plan(gaps=[(A, 0, 20, 'hide')]), FPS)['timeline']
        self.assertIsNone(at(hidden, A, 1))
        self.assertIsNone(at(hidden, A, 19))
        self.assertEqual(at(hidden,A,20), NEXT)
        filled = resolve_repairs(rows, plan(gaps=[(A, 0, 20, 'interpolate')]), FPS)['timeline']
        self.assertEqual(at(filled,A,10),[25,35,45,65])
        self.assertIsNone(at(filled,A,31))

    def test_adjacent_fragment_checkpoints_do_not_invent_motion(self):
        rows = [row(0,T001=BOX),row(10,T002=NEXT)]
        repaired = resolve_repairs(rows,plan([(A,B)]),FPS)
        self.assertEqual(repaired['gaps'][0]['missing_checkpoints'],0)
        self.assertIsNone(at(repaired['timeline'], A, 5))
        filled = resolve_repairs(rows,plan([(A,B)],[(A,0,10,'interpolate')]),FPS)
        self.assertEqual(at(filled['timeline'], A, 5),[25,35,45,65])

    def test_chain_and_conflict_no_duplicate_identity(self):
        rows = self.rows + [row(50,T004=BOX,T003=OTHER)]
        merged = resolve_repairs(rows,plan([(A,B),(A,'T004')]),FPS)
        self.assertEqual(merged['tracks'][0]['members'],[A,B,'T004'])
        self.assertEqual(at(merged['timeline'],A,50),BOX)
        self.assertIsNone(at(merged['timeline'],A,49))
        with self.assertRaises(ValueError):
            resolve_repairs(rows,plan([(A,B),(A,C)]),FPS)
        with self.assertRaises(ValueError):
            resolve_repairs(rows,plan([(A,B),(A,B)]),FPS)

    def test_invalid_and_long_gaps_rejected(self):
        rows = [row(0,T001=BOX),row(10),row(40,T002=NEXT)]
        for bad in [plan([(A,B)],[(A,0,40,'interpolate')]),
                    plan([(A,B)],[(A,0,10,'interpolate')]),
                    plan([(A,B)],[(B,0,40,'hide')]),
                    plan([(A,B)],[(A,0,40,'hide'),(A,0,40,'hide')]),
                    {'merges':[{'keep':A,'join':{}}]},
                    {'gaps':[{'track_id':A,'start_frame':True,'end_frame':40,'mode':'hide'}]}]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                resolve_repairs(rows,bad,FPS)
        self.assertIsNone(at(resolve_repairs(rows,plan([(A,B)]),FPS)['timeline'],A,20))

    def test_ui_repair_state_machine(self):
        if not shutil.which('node'):
            self.skipTest('Node.js is not installed')
        root=Path(__file__).resolve().parents[1]
        plans=[plan([(A,B)]),plan([(A,B)],[(A,10,30,'interpolate')]),
               plan([(A,B)],[(A,10,30,'hide')])]
        split={'kind':'split','source':B,'target':'S001','start_frame':30,'end_frame':30}
        reconnect={'kind':'reconnect','source':'S001','target':A,'start_frame':30,'end_frame':30}
        plans += [{**plan(), 'operations':[split]}, {**plan(), 'operations':[split,reconnect]}]
        session={'id':'0123456789ab','analysis_version':'v17','fps':FPS,'frames':41,
                 'analysis_width':200,'analysis_height':100,
                 **resolve_repairs(self.rows,None,FPS)}
        payload={'session':session,'cases':[{'plan':p,'data':resolve_repairs(self.rows,p,FPS)} for p in plans]}
        subprocess.run(['node',str(root/'tests/track_repair_ui_state.js'),str(root)],
                       input=json.dumps(payload),text=True,check=True,timeout=20)

    def test_browser_and_export_coordinate_parity(self):
        if not shutil.which('node'):
            self.skipTest('Node.js is not installed')
        root=Path(__file__).resolve().parents[1]
        cases=[]
        for p in [None,plan([(A,B)]),plan([(A,B)],[(A,10,30,'interpolate')])]:
            rows=resolve_repairs(self.rows,p,FPS)['timeline']
            edits=[{'frame':5,'box':[12,21,32,52]}]
            cases.append({'rows':rows,'tid':A,'keyframes':edits,
                          'expected':[at(rows,A,f,edits) for f in range(42)]})
        js="""require(process.argv[1]);
const fs=require('fs'), cases=JSON.parse(fs.readFileSync(0,'utf8'));
for(const c of cases){
  const points=KeyframeCorrections.merged(c.rows,c.tid,c.keyframes);
  const got=c.expected.map((_,i)=>KeyframeCorrections.at(points,i));
  if(JSON.stringify(got)!==JSON.stringify(c.expected))throw new Error('Preview/export mismatch');
}"""
        subprocess.run(['node','-e',js,str(root/'app/frontend/corrections.js')],
                       input=json.dumps(cases),text=True,check=True)


if __name__=='__main__':
    unittest.main()
