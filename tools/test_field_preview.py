"""Live preview must keep updating even during a slow pose solve."""
import queue
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import field_station as station


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.stop=threading.Event()
        self.cam=station.Camera("side","offline",self.stop,queue.Queue(),Mock())
        self.cam.shape=(1920,1080)
        self.cam.live=SimpleNamespace(origin=0,number=0,piece=None,checked=set(),observe=Mock(),
                                      change=SimpleNamespace(waiting=False,hold=False))
        self.frame=np.zeros((1080,1920,3),np.uint8)

    def test_pose_and_detector_can_both_be_busy(self):
        tracking,detecting,release=threading.Event(),threading.Event(),threading.Event()
        def slow_pose(*args):
            tracking.set()
            release.wait(3)
            return None,0
        def slow_detect(*args):
            detecting.set()
            release.wait(3)
            return np.empty((0,4)),0,0
        cam=self.cam
        cam.model.predict.side_effect=slow_detect
        cam.latest=self.frame,1.
        with patch.object(station,"register",slow_pose):
            cam.tracker.start()
            cam.annotator.start()
            try:
                self.assertTrue(tracking.wait(2) and detecting.wait(2))
                self.assertEqual(cam.latest_preview()[2],1.)
                cam.latest=np.full_like(self.frame,90),1.04
                img,_,stamp=cam.latest_preview(1.)
                self.assertEqual(stamp,1.04)
                self.assertEqual(img[0,0,0],90)
            finally:
                self.stop.set()
                release.set()
                cam.tracker.join(3)
                cam.annotator.join(3)
        self.assertTrue(cam.ui.empty())

    def test_top_lamp_marks_expire_before_next_slow_recovery(self):
        cam=self.cam
        cam.view="top"
        cam.live.lamp_only=True
        points=np.zeros((11,2))
        cam.pose_result=(1.,points,100)
        with patch.object(cam,"render") as render:
            for stamp,expected in [(2.3,points),(2.7,None)]:
                cam.latest=self.frame,stamp
                cam.latest_preview()
                self.assertIs(render.call_args.args[4],expected)

    def test_expired_or_prior_round_boxes_hidden(self):
        self.cam.tool_result=(1.,np.array([[10,10,50,50]]),15)
        for origin,stamp in [(0.,1.4),(1.02,1.04)]:
            self.cam.live.origin=origin
            self.cam.latest=self.frame,stamp
            img,info,_=self.cam.latest_preview()
            self.assertFalse(img.any())
            self.assertIn("检测更新中",info)

    def test_pose_only_preserves_tool_hint(self):
        live=SimpleNamespace(lock=threading.Lock(),session=True,origin=0,piece=object(),
                             hint="new",change=Mock())
        live.change.waiting=False
        live.change.pose.return_value=None
        station.Live.observe(live,"side",1.,self.frame,None,None,True)
        self.assertEqual(live.hint,"new")

    def test_partial_overlay_is_not_a_pose_and_expires(self):
        cam=self.cam
        cam.live.checked={"P01"}
        cam.latest=self.frame,1.1
        cam.pose_result=(1.,None,0)
        cam.preview_hint=(1.,np.array([[[100.,100.]],[[100.,150.]]]))
        with patch.object(station,"LABELS",["P01"]),patch.object(station,"COUNT",1):
            img,info,_=cam.latest_preview()
            self.assertIn("仅供参考",info)
            self.assertTrue(img.any())
            self.assertTrue(np.array_equal(img[:,:,1],img[:,:,2]))
            self.assertIsNone(cam.pose_result[1])
            cam.live.change.hold=True
            self.assertFalse(cam.latest_preview()[0].any())
            cam.live.change.hold=False
            cam.live.origin=1.05
            self.assertFalse(cam.latest_preview()[0].any())
            cam.live.origin=0.
            cam.latest=self.frame,3.2
            self.assertFalse(cam.latest_preview()[0].any())
        cam.live.observe.assert_not_called()

    def test_current_frame_support_required(self):
        import field_vision as geom
        loc=geom.SideLocator.__new__(geom.SideLocator)
        pts=np.float32([[x,y] for y in (80,170,260) for x in (80,160,240,320)])
        loc.shafts=np.stack([pts,pts])
        start=np.random.default_rng(29).integers(0,255,(360,400),dtype=np.uint8)
        img=start.copy()
        img[220:]=0
        eye=np.eye(3)
        with patch.object(geom,"COUNT",11):
            self.assertTrue(loc.verify_visible_part(start,img,eye,eye))
            self.assertFalse(loc.verify_visible_part(start,np.zeros_like(img),eye,eye))
            moved=eye.copy()
            moved[0,2]=25
            self.assertFalse(loc.verify_visible_part(start,img,eye,moved))
