import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from field_vision import Locator, TopLocator, valid_axes
from lamp_background import learn, observe
from lamp_spot import lamp
from top_scene import Scene


class AutoCameraTests(unittest.TestCase):
    def test_recovery_requires_distributed_current_frame_evidence(self):
        loc = Locator.__new__(Locator)
        loc.width = 960
        a = np.float32([(x,y) for x in range(120,850,100) for y in range(100,450,80)])
        cfg = dict(tip_centers_4k=a[:11]*4, nearby_exclusions_4k=a[11:30]*4)
        loc.refs = {"site_top": (cfg,None,None)}
        frame = np.zeros((540,960,3),np.uint8)
        result = loc.fit_site(frame,a,a+20)
        np.testing.assert_allclose(result["points"],a[:11]+20,atol=.01)
        np.testing.assert_allclose(result["exclude"],a[11:30]+20,atol=.01)
        self.assertIsNone(loc.fit_site(frame,a/3,a/3+20))
        self.assertIsNone(loc.fit_site(frame,a,a*[-1,1]+[960,0]))
        self.assertIsNone(loc.fit_site(frame,a,a+500))
        dup = np.tile(a[::3],(2,1))
        self.assertIsNone(loc.fit_site(frame,dup,dup+20,combined=True))

    def test_rotation_does_not_allow_mirror_or_shear(self):
        for angle in np.linspace(0, 2*np.pi, 17):
            x,y = 100*np.cos(angle), 100*np.sin(angle)
            self.assertTrue(valid_axes([x,y],[-y,x]))
            self.assertFalse(valid_axes([x,y],[y,-x]))
        self.assertFalse(valid_axes([100,0],[80,90]))
        self.assertFalse(valid_axes([np.nan,0],[0,100]))

    def test_rotated_conflict_is_uncertain(self):
        locator = TopLocator.__new__(TopLocator)
        locator.fast,locator.full = Mock(),Mock()
        frame = np.zeros((1080,1920,3),np.uint8)
        result = dict(template="site_top", turned=True, points=[[100,100]]*11)
        locator.fast.locate.return_value = result
        for other in [None, dict(result,template="B_top"), dict(result,points=[[150,100]]*11)]:
            locator.full.locate.return_value = other
            self.assertIsNone(locator.locate(frame))
        locator.full.locate.return_value = result
        self.assertIs(locator.locate(frame),result)

    @patch("lamp_spot.current",return_value=None)
    def test_static_red_and_new_light(self, profile):
        frame = np.zeros((540,960,3),np.uint8)
        frame[120:124,200:204,2] = 180
        base = observe(frame)
        frame[320:324,400:404,2] = 220
        bg = learn([base]*5+[observe(frame)]*3)
        self.assertEqual(lamp(frame,background=bg),(804,644))
        frame[320:324,400:404,2] = 0
        frame[120:124,200:204,2] = 231
        self.assertIsNone(lamp(frame,background=bg))
        frame[120:124,200:204,2] = 255
        self.assertEqual(lamp(frame,background=bg),(404,244))
        with self.assertRaises(ValueError):
            learn([base]*7)
        with self.assertRaises(ValueError):
            learn([np.full_like(base,200)]*8)

    def test_background_roundtrip_and_legacy(self):
        scene=Scene([],np.full((48,120,3),100,np.uint8))
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"scene.json"
            path.write_text(scene.encode(),encoding="utf8")
            self.assertIsNone(Scene.load(path).lamp_background)
            scene.lamp_background=np.full((540,960),123,np.uint8)
            path.write_text(scene.encode(),encoding="utf8")
            np.testing.assert_array_equal(Scene.load(path).lamp_background,scene.lamp_background)
