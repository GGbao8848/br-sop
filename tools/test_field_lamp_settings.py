import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np

import lamp_demo
from lamp_spot import DEFAULT, LampSettings, lamp, load_settings


class LampSettingsTests(unittest.TestCase):
    def test_local_round_trip_and_bad_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"lamp_settings.json"
            self.assertEqual(load_settings(path), DEFAULT)
            cfg = LampSettings(left=20, area=124, gap=240)
            cfg.save(path)
            self.assertEqual(load_settings(path), cfg)
            for bad in (dict(left=85, right=75), dict(top=99), dict(red=-1),
                        dict(jitter=True), dict(frames=20, duration=500)):
                with self.assertRaises(ValueError):
                    LampSettings(**bad)

    def test_edge_zoom_and_region(self):
        image = np.zeros((1080,1920,3), np.uint8)
        cv.circle(image, (110,990), 12, (90,85,247), -1)
        info = {}
        self.assertEqual(lamp(image, info=info), (110,990))
        self.assertGreater(info["area"], 48)
        self.assertIsNone(lamp(image, LampSettings(left=10)))
        self.assertIsNone(lamp(image, LampSettings(area=40), info))
        self.assertIn("过大", info["reason"])

    def test_adjustable_weak_lamp(self):
        image = np.zeros((1080,1920,3), np.uint8)
        image[230:240,700:710] = (55,55,155)
        self.assertIsNone(lamp(image))
        self.assertIsNotNone(lamp(image, LampSettings(red=130)))

    def test_glint_and_partial_occlusion(self):
        live = lamp_demo.LampLive.__new__(lamp_demo.LampLive)
        live.change = lamp_demo.TopChange()
        live.piece = None
        live.debug = True
        for gap, expected in ((80, False), (240, True)):
            live.settings = LampSettings(frames=5, gap=gap)
            live.clear(0.)
            samples = [(200,150)]*3 + [None]*3 + [(200,150)]*3 + [None]*8
            with patch.object(lamp_demo, "lamp", side_effect=samples):
                for i in range(len(samples)):
                    live.read_lamp(None, i*.04, i*.04)
            self.assertEqual(bool(live.pending), expected)
            self.assertTrue(live.diagnostic["result"])

    def test_distant_lamp_after_constant_reflection(self):
        live = lamp_demo.LampLive.__new__(lamp_demo.LampLive)
        live.change = lamp_demo.TopChange()
        live.piece = None
        live.clear(0)
        seq = [(150,130)]*50 + [(750,330)]*8 + [None]*8
        with patch.object(lamp_demo, "lamp", side_effect=seq):
            for i in range(len(seq)):
                live.read_lamp(None, i*.04, i*.04)
        self.assertEqual(len(live.pending), 1)
        self.assertEqual(live.pending[0][1][0], [750,330])

    def test_clipped_spot_is_rejected(self):
        frame = np.zeros((1080,1920,3), np.uint8)
        frame[0:8,110:120] = (90,85,247)
        info = {}
        self.assertIsNone(lamp(frame, info=info))
        self.assertIn("边界", info["reason"])

    def test_rapid_early_once_and_rearm(self):
        live = lamp_demo.LampLive.__new__(lamp_demo.LampLive)
        live.change = lamp_demo.TopChange()
        live.piece = None
        live.clear(0)
        live.settings = LampSettings(rapid=1, frames=3, gap=100)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"rapid.json"
            live.settings.save(path)
            self.assertEqual(load_settings(path), live.settings)
            path.write_text('{"frames": 4}')
            self.assertEqual(load_settings(path).rapid, 0)
        spot = (150,130)
        samples = [spot]*55 + [None]*4 + [spot]*3
        with patch.object(lamp_demo, "lamp", side_effect=samples):
            for i in range(len(samples)):
                live.read_lamp(None, i*.04, i*.04)
                self.assertEqual(len(live.pending), 0 if i<2 else 1 if i<61 else 2)

    def test_rapid_rejects_short_flash_and_motion(self):
        live = lamp_demo.LampLive.__new__(lamp_demo.LampLive)
        live.change = lamp_demo.TopChange()
        live.piece = None
        live.clear(0)
        live.settings = LampSettings(rapid=1, frames=3, gap=100)
        samples = [(120,100)]*2 + [None]*4 + [(120+i*14,100) for i in range(6)] + [None]*4
        with patch.object(lamp_demo, "lamp", side_effect=samples):
            for i in range(len(samples)):
                live.read_lamp(None, i*.04, i*.04)
        self.assertFalse(live.pending)

    def test_two_frames_require_rapid_and_adjacent_stable_samples(self):
        with self.assertRaises(ValueError):
            LampSettings(frames=2)
        with self.assertRaises(ValueError):
            LampSettings(rapid=1,frames=1)
        for second,delay,expected in [((102,100),.04,1),((102,100),.08,0),
                                      ((113,100),.04,0),((102,100),0,0)]:
            live = lamp_demo.LampLive.__new__(lamp_demo.LampLive)
            live.change = lamp_demo.TopChange()
            live.piece = None
            live.clear(0)
            live.settings = LampSettings(rapid=1, frames=2, gap=100)
            with patch.object(lamp_demo, "lamp", side_effect=[(100,100),second,None]):
                live.read_lamp(None,0,0)
                self.assertFalse(live.pending)
                live.read_lamp(None,delay,delay)
                self.assertEqual(len(live.pending),expected)
                live.read_lamp(None,.3,.3)
                self.assertEqual(len(live.pending),expected)
