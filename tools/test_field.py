"""Synthetic, non-network tests of association and reporting."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from field_review import Track, sync, report
import field_vision as geom

def track(delay=0):
    rng=np.random.default_rng(42)
    data=[dict(pts_ms=delay+40*i,red=16 if 51<=i<=57 else 0,
              xyxy_1280x720=f"[[{x},10,{x+30},240]]")
          for i,x in enumerate(rng.integers(0,120,220))]
    return Track(data)

class TestField(unittest.TestCase):
    def test_pose_guard(self):
        loc=geom.SideLocator.__new__(geom.SideLocator)
        loc.shafts=np.float32([[[500,400],[1200,750]],[[500,440],[1200,790]]])
        shift=np.array([[1.,0,-180],[0,1,-80],[0,0,1]])
        self.assertTrue(loc.valid_geometry(shift))
        for bad in (np.array([[-1.,0,1600],[0,1,0],[0,0,1]]),
                    np.diag([1.,.35,1.]),np.array([[1.,0,-700],[0,1,0],[0,0,1]])):
            self.assertFalse(loc.valid_geometry(bad))

    def test_no_stale_pose(self):
        loc=geom.SideLocator.__new__(geom.SideLocator)
        loc.prior=np.eye(3)
        loc.keyframe=object()
        with patch.object(loc,"from_keyframe",return_value=None), \
             patch.object(loc,"follow",return_value=None), \
             patch.object(loc,"near_fit",return_value=None), \
             patch.object(loc,"wide_fit",return_value=None):
            self.assertIsNone(loc.locate(np.zeros((1080,1920,3),np.uint8)))
            self.assertIsNone(loc.prior)

    def test_shift(self):
        a,b=track(),track(400)
        idx,cc,dt=sync(a,b,100)
        self.assertEqual(idx,100)
        self.assertGreater(cc,.99)
        self.assertLessEqual(abs(dt-400),20)
        self.assertEqual(len(a.windows()),1)
        a.motion[:]=0
        self.assertIsNone(sync(a,b,100))

    def test_bad_clock(self):
        with self.assertRaises(ValueError):
            Track([dict(pts_ms=0)]*5)
        a=track()
        a.ts[5:]+=500
        self.assertIsNone(a.window(6))
        a.boxes[41]=np.ones((2,4))
        self.assertIsNone(a.window(40))
        self.assertIsNone(a.window(1))

    def test_points(self):
        p=np.float32([[40,110],[140,110]])
        first=[np.float32([30,10,50,110])]*9
        second=[np.float32([130,10,150,110])]*9
        with patch.object(geom,"COUNT",1),patch.object(geom,"LABELS",["P01","N01"]):
            def match(a,b):return geom.associate(np.array([p,p]),p,a,b)[0]
            self.assertEqual(match(first,first),"P01")
            self.assertEqual(match(first,second),"unknown")
            self.assertEqual(match(second,second),"other")
            self.assertEqual(match(first[:6]+second[:3],first),"unknown")
            self.assertEqual(match(first[:7]+second[:2],first),"unknown")
            self.assertEqual(match(first[:7]+[None,None],first),"unknown")

    def test_report(self):
        img=np.zeros((1080,1920,3),dtype=np.uint8)
        with patch.object(geom,"LABELS",["P01"]):
            pic=geom.panel(img,np.float32([25,50,250,300]),np.float32([[150,200]]),["P01"],True)
            self.assertEqual(len(pic["marks"]),1)
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            report(dict(events=[dict(sidePic=pic,geometry="P01",state="hit")],target_count=1),d)
            self.assertIn("data:image/jpeg",(d/"review.html").read_text(encoding="utf8"))
            self.assertNotIn("image/jpeg",(d/"summary.json").read_text(encoding="utf8"))

if __name__=="__main__":unittest.main()
