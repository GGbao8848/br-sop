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
        self.cam.live=SimpleNamespace(origin=0,checked=set(),observe=Mock(),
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
        live.change.pose.return_value=None
        station.Live.observe(live,"side",1.,self.frame,None,None,True)
        self.assertEqual(live.hint,"new")
