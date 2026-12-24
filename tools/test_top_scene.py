import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

import lamp_demo as demo
from top_scene import Scene, sample
from field_events import Session


class SceneTests(unittest.TestCase):
    def setUp(self):
        self.bar=[[0,435],[1919,435],[1919,505],[0,505]]
        self.gray=np.full((1080,1920,3),92,np.uint8)
        self.part=self.gray.copy()
        self.part[285:625,420:1400]=175
        self.scene=Scene.learn([self.bar],[sample(self.gray)]*8)

    def test_ignored_reflection_and_visible_workpiece(self):
        img=self.gray.copy()
        img[435:505]=250
        self.assertTrue(self.scene.empty(img))
        self.assertFalse(self.scene.empty(self.part))
        with TemporaryDirectory() as td:
            path=Path(td)/"scene.json"
            path.write_text(self.scene.encode(),encoding="utf8")
            scene=Scene.load(path)
            self.assertTrue(scene.protected([100,397]))
            self.assertFalse(scene.protected([100,396]))
            self.assertEqual(scene.masks[960][235,200],0)
            self.assertTrue(scene.empty(img))
            path.write_text("{}",encoding="utf8")
            with self.assertRaises(ValueError):Scene.load(path)

    def test_invalid_or_unstable_scene_rejected(self):
        with self.assertRaises(ValueError):
            Scene.learn([], [sample(self.gray)]*6+[sample(self.part)])
        with self.assertRaises(ValueError):
            Scene([[[0,0],[1919,0],[1919,1079],[0,1079]]])
        with self.assertRaises(ValueError):Scene.learn([], [sample(self.gray)*0]*8)

    def test_blocked_target_is_not_a_hit_in_either_mode(self):
        box=np.array([100.,300.,200.,500.])
        points=np.array([demo.contact(box)])
        model=Mock()
        model.predict.return_value=([box/1.5],None,None)
        with patch.object(demo,"register",return_value=(points,80)), \
             patch.object(demo,"COUNT",1),patch.object(demo,"LABELS",["P01"]):
            event={}
            self.assertTrue(demo.decide(model,[None]*9,event,self.scene))
            self.assertEqual(event["blocked_point"],"P01")
            self.assertEqual(event["state"],"unknown")
            self.assertFalse(event["joint"])
            from point_rules import decide_point
            for order in (None,("P01",)):
                self.assertFalse(decide_point(order,set(),event["geometry"],event["state"])[0])

    def test_short_empty_and_outage_both_require_new_empty_proof(self):
        for short in (False,True):
            change=demo.TopChange(self.scene)
            change.loading(True); change.loaded()
            if short:
                for i in range(5):
                    change.table("top",.12*i,self.gray)
                self.assertEqual(change.table("top",.60,self.part),"uncertain")
            change.fault()
            with patch.object(demo,"COUNT",1):
                for t in (1.,1.6,2.2):
                    self.assertIsNone(change.pose("top",t,self.part,[[25,25]]))
                self.assertTrue(change.hold)
                for i in range(8):
                    self.assertIsNone(change.table("top",3+i*.12,self.gray))
                self.assertEqual(change.table("top",3.96,self.gray),"removed")
                self.assertIsNone(change.pose("top",4.1,self.part,[[25,25]]))
                self.assertEqual(change.pose("top",4.6,self.part,[[25,25]]),"loaded")

    def test_interruption_keeps_archive_but_freezes_active_piece(self):
        with TemporaryDirectory() as td, patch.object(demo,"COUNT",1):
            live=demo.LampLive()
            live.configure_scene(self.scene)
            live.start(Session(Path(td),0.))
            def feed(i,img):
                for v in ("side","top"):
                    live.feed(v,img,i*.04,i*40+1,i)
                live.observe("top",i*.04,img,None,[[100,100]],True)
            try:
                for i in range(16):feed(i,self.part)
                old=live.piece
                self.assertIsNotNone(old)
                with self.assertRaises(ValueError):live.configure_scene(None)
                live.fault("top",.65,"lost")
                for i in range(50,80):feed(i,self.part)
                self.assertIs(old,live.piece)
                self.assertTrue(live.change.hold)
                self.assertFalse(live.pending)
                for i in range(80,110):feed(i,self.gray)
                self.assertIsNone(live.piece)
                for i in range(110,126):feed(i,self.part)
                self.assertEqual(live.number,2)
                self.assertFalse(live.checked)
            finally:
                self.assertTrue(live.stop().wait(5))
            data=json.loads((old.out/"summary.json").read_text(encoding="utf8"))
            self.assertTrue(data["needs_review"])
            self.assertIn("lost",data["issues"])
