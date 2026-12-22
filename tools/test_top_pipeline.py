"""Registration must use current pixels even when the fast path loses support."""
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

import field_vision
import lamp_demo
from yolox_bench import decode


class TopPipelineTests(unittest.TestCase):
    def test_fallback_never_returns_last_frame(self):
        top = field_vision.TopLocator.__new__(field_vision.TopLocator)
        top.fast, top.full = Mock(), Mock()
        frame = np.zeros((1080, 1920, 3), np.uint8)
        good = dict(template="B_top", inliers=100, median_inlier_px=1.)
        top.fast.locate.return_value = good
        self.assertIs(top.locate(frame), good)
        top.full.locate.assert_not_called()
        top.full.locate.return_value = None
        for weak in (None, dict(good, inliers=59), dict(good, median_inlier_px=2.6),
                     dict(good, template="A_top")):
            current = frame.copy()
            top.fast.locate.return_value = weak
            self.assertIsNone(top.locate(current))
            self.assertIs(top.full.locate.call_args.args[0], current)
        self.assertEqual(top.full.locate.call_count, 4)
        top.full.locate.return_value = good
        self.assertIs(top.locate(frame), good)

    def test_parallel_same_pulse_and_no_credit_without_pose(self):
        started, predicting = threading.Event(), threading.Event()
        frames = [object() for _ in range(9)]
        model = Mock()

        def locate(loc, view, image):
            self.assertIs(image, frames[4])
            started.set()
            self.assertTrue(predicting.wait(2))
            return None, 0

        def predict(image):
            predicting.set()
            self.assertTrue(started.wait(2))
            return np.array([[20, 10, 60, 90]]), 0, 1.

        model.predict.side_effect = predict
        event = {}
        with patch.object(lamp_demo, "register", locate):
            self.assertTrue(lamp_demo.decide(model, frames, event))
        self.assertEqual([c.args[0] for c in model.predict.call_args_list], frames[1:8:3])
        self.assertNotIn("joint", event)

    def test_sparse_decode_all_strides_preserves_shared_buffer(self):
        for size in (416, 640, 416):
            offsets = np.cumsum([0, (size//8)**2, (size//16)**2])
            raw = np.zeros((1, offsets[-1] + (size//32)**2, 7), np.float32)
            raw[0, offsets+1, :] = [0, 1, 0, 0, .8, .1, .9]
            raw.flags.writeable = False
            boxes, scores, classes = decode(raw, size)
            s = np.array([8, 16, 32])
            np.testing.assert_allclose(boxes, np.outer(s, [.5, .5, 1.5, 1.5]))
            np.testing.assert_allclose(scores, [.72]*3)
            np.testing.assert_array_equal(classes, [1]*3)
            self.assertFalse(len(decode(raw, size, .85)[0]))
