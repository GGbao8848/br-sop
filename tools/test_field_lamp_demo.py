import queue
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import field_station
import lamp_demo as demo
from lamp_spot import lamp


class TopLampTests(unittest.TestCase):
    def test_side_capture_without_model_or_pose_threads(self):
        cam = field_station.Camera("side", None, None, None, None)
        cam.live = SimpleNamespace(lamp_only=True, lamp_preview=None)
        cam.worker, cam.annotator, cam.tracker = Mock(), Mock(), Mock()
        cam.start()
        cam.worker.start.assert_called_once()
        cam.annotator.start.assert_not_called()
        cam.tracker.start.assert_not_called()
        cam.latest = (np.zeros((1080, 1920, 3), np.uint8), 1.)
        self.assertIsNone(cam.latest_preview(None, False)[0])

    def test_lamp_and_orange_reflection(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[220:226, 902:908] = (130, 123, 250)
        self.assertEqual(lamp(frame), (904, 222))
        frame[220:226, 902:908] = (60, 166, 248)
        self.assertIsNone(lamp(frame))

    def test_stable_pulse_only(self):
        live = demo.LampLive.__new__(demo.LampLive)
        live.change = demo.TopChange()
        live.piece = None
        for count, step, accepted in [(3, 0, False), (9, 8, False),
                                      (46, 0, False), (8, 1, True)]:
            live.clear(0)
            samples = [(900+i*step, 230) for i in range(count)] + [None]*8
            with patch.object(demo, "lamp", side_effect=samples):
                for i in range(len(samples)):
                    live.read_lamp(None, .04*i, .04*i)
            self.assertEqual(bool(live.pending), accepted)

    def test_side_cannot_open_or_empty(self):
        change = demo.TopChange()
        metal = np.full((1080, 1920, 3), 130, np.uint8)
        green = np.full_like(metal, (60, 115, 65))
        xy = np.array([[350., 350.], [550., 650.]])
        with patch.object(demo, "COUNT", 2):
            for t in (0., .5):
                self.assertIsNone(change.pose("side", t, metal, xy))
            self.assertTrue(change.waiting)
            self.assertIsNone(change.pose("top", .6, metal, xy))
            self.assertEqual(change.pose("top", 1.2, metal, xy), "loaded")
            for i in range(12):
                self.assertIsNone(change.table("side", 2+i*.12, green))
                self.assertIsNone(change.table("top", 2+i*.12, metal))
            change.fault()
            self.assertTrue(change.hold)
            self.assertIsNone(change.pose("top", 4., metal, xy))
            self.assertIsNone(change.pose("top", 4.5, metal, xy))
            self.assertTrue(change.hold)
            for t in (5., 5.15, 5.3, 5.45, 6., 6.15, 6.3, 6.45, 6.6, 6.75):
                self.assertIsNone(change.table("top", t, green))
            self.assertEqual(change.table("top", 6.92, green), "removed")
            self.assertTrue(change.waiting)

    def test_ambiguity_movement_and_exclusion(self):
        box = np.array([1440., 80., 1650., 250.])
        pt = demo.contact(box)
        points = np.array([pt, pt+[6, 0]])
        self.assertIsNone(demo.pick(points, [box]*3))
        points[1] += [80, 0]
        self.assertEqual(demo.pick(points, [box]*3), 0)
        self.assertIsNone(demo.pick(points, [box, box, box+[35, 0, 35, 0]]))
        model = Mock()
        model.predict.return_value = ([box/1.5], None, None)
        event = {}
        with patch.object(demo, "register", return_value=(points[::-1], 99)), \
             patch.object(demo, "LABELS", ["P01", "N01"]), patch.object(demo, "COUNT", 1):
            demo.decide(model, [None]*9, event)
        self.assertEqual(event["state"], "other")

    def test_stale_feed_never_clears_progress(self):
        live = demo.LampLive.__new__(demo.LampLive)
        live.lock = threading.Lock()
        live.session = SimpleNamespace(start=0.)
        live.clear(0.)
        live.last_at, live.offsets = 1., {}
        live.piece = SimpleNamespace(checked={'P01'},interrupt=lambda:None)
        from station_runtime import Health
        live.health=Health()
        live.tasks = queue.Queue()
        live.change = demo.TopChange()
        live.change.loading(True); live.change.loaded()
        live.last_packet = {"side": (0., 1, 0.)}
        for i in range(40):
            live.feed("top", None, 1+i*.04, 1+i*40, i)
        self.assertEqual(live.checked, {"P01"})
        self.assertFalse(live.change.waiting)
        self.assertTrue(live.change.hold)
