"""Regression tests for manual geometry, visibility and JS/Python parity."""
import json
import subprocess
import unittest
from pathlib import Path
from src.tracking.keyframes import box_at, corrected_anchors, validate_keyframes

ID='T001'
ROWS=[
    {'frame':0,'boxes':{ID:[0,0,20,20],'T002':[5,5,15,15]}},
    {'frame':10,'boxes':{ID:[10,10,30,30],'T002':[5,5,15,15]}},
    {'frame':20,'boxes':{}},
    {'frame':30,'boxes':{ID:[30,30,50,50]}},
    {'frame':40,'boxes':{ID:[40,40,60,60]}},
]
EDIT=[{'frame':5,'box':[20,30,40,50]},{'frame':10,'box':[30,30,50,50]}]

class CorrectionsTest(unittest.TestCase):
    def test_anchors_and_hidden_state(self):
        edits=validate_keyframes(EDIT,ROWS,ID,41,100,100)
        a=corrected_anchors(ROWS,ID,edits)
        frames=[f for f,_ in a]
        self.assertEqual(box_at(a,frames,5),EDIT[0]['box'])
        self.assertEqual(box_at(a,frames,10),EDIT[1]['box'])
        self.assertEqual(box_at(a,frames,2),[8,12,28,32])
        self.assertEqual(box_at(a,frames,15),EDIT[1]['box'])
        self.assertIsNone(box_at(a,frames,20))
        self.assertIsNone(box_at(a,frames,29))
        self.assertEqual(box_at(a,frames,35),[35,35,55,55])
        self.assertEqual(ROWS[1]['boxes'][ID],[10,10,30,30])
        self.assertEqual(corrected_anchors(ROWS,'T002')[1][1],[5,5,15,15])
    def test_input_validation(self):
        for edits in [
            [{'frame':21,'box':[1,1,2,2]}],
            [{'frame':41,'box':[1,1,2,2]}],
            [{'frame':1,'box':[1,1,101,2]}],
            [{'frame':1,'box':[1,1,1,2]}],
            [{'frame':True,'box':[1,1,2,2]}],
            [{'frame':1,'box':[1,1,2,float('nan')]}],
            EDIT+EDIT,
        ]:
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                validate_keyframes(edits,ROWS,ID,41,100,100)
    def test_js_parity(self):
        js=Path(__file__).resolve().parents[1]/'app/frontend/corrections.js'
        code=f"""
require({json.dumps(str(js))});
const rows={json.dumps(ROWS)}, edits={json.dumps(EDIT)};
const a=KeyframeCorrections.merged(rows,'T001',edits);
console.log(JSON.stringify(Array.from({{length:41}},(_,i)=>KeyframeCorrections.at(a,i))));
"""
        try:
            values=json.loads(subprocess.check_output(['node','-e',code],text=True))
        except FileNotFoundError:
            self.skipTest('Node unavailable')
        a=corrected_anchors(ROWS,ID,EDIT);frames=[f for f,_ in a]
        for f,actual in enumerate(values):
            expected=box_at(a,frames,f)
            if expected is None:self.assertIsNone(actual)
            else:
                for x,y in zip(actual,expected):self.assertAlmostEqual(x,y)
if __name__=='__main__':unittest.main()
