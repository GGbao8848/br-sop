import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np

from lamp_demo import upright_lower_point, resolve_vertical_pair
from lamp_spot import lamp


class ContextTests(unittest.TestCase):
    @patch("lamp_spot.current", return_value=SimpleNamespace(short_diagonal=True, zones=()))
    def test_background_and_phone_cannot_mask_tool(self, _):
        frame = np.zeros((540,960,3), np.uint8)
        bg = np.zeros(frame.shape[:2], np.uint8)
        cv.circle(frame, (100,200), 3, (110,80,255), -1)
        self.assertIsNotNone(lamp(frame))
        self.assertIsNone(lamp(frame, background=bg))
        frame[209:235,94:106] = (255,230,180)
        self.assertIsNone(lamp(frame, background=bg))
        bg[200,300] = 224
        cv.circle(frame, (300,200), 3, (75,60,255), -1)
        frame[209:235,294:306] = (255,230,180)
        frame[189:192,295:306] = (10,150,190)
        self.assertEqual(lamp(frame, background=bg), (600,400))
        cv.circle(frame, (300,200), 3, (75,60,225), -1)
        self.assertIsNone(lamp(frame, background=bg))

    def test_vertical_pair_requires_stability_and_clearance(self):
        points = np.zeros((12,2))
        points[7:9] = [[1296,288],[1304,354]]
        boxes = np.array([[1286,99,1358,334]]*3)
        self.assertEqual(upright_lower_point(points,boxes),8)
        self.assertIsNone(upright_lower_point(points,boxes-[0,0,0,50]))
        points[11] = [1310,330]
        self.assertIsNone(upright_lower_point(points,boxes))
        points[11] = 0
        boxes[0,0] -= 14
        self.assertIsNone(upright_lower_point(points,boxes))

    def test_truncated_box_requires_shaft_and_rim_in_three_frames(self):
        points = np.zeros((12,2))
        points[7:9] = [[96,54],[100,120]]
        boxes = np.array([[68,0,132,86]]*3)
        # Use a larger image so the full handle fits above the pair.
        points[7:9,1] += 100
        boxes[:,3] += 100
        frame = np.zeros((260,200,3), np.uint8)
        frame[218:222,92:108] = 190
        frames = [frame]*9
        self.assertIsNone(resolve_vertical_pair(points,boxes,frames,7))
        frame[174:204,92:108] = 150
        self.assertEqual(resolve_vertical_pair(points,boxes,frames,7),8)
        self.assertEqual(resolve_vertical_pair(points,boxes,frames,None),8)
        self.assertEqual(resolve_vertical_pair(points,boxes,frames,4),4)
        self.assertEqual(resolve_vertical_pair(points,boxes-[0,0,0,30],frames,7),7)
        points[11] = [100,217]
        self.assertIsNone(resolve_vertical_pair(points,boxes,frames,7))
        points[11] = 0
        frames[7] = np.zeros_like(frame)
        self.assertIsNone(resolve_vertical_pair(points,boxes,frames,7))

    @patch("lamp_spot.current", return_value=SimpleNamespace(short_diagonal=True, zones=()))
    def test_angled_screen_needs_vertical_strip_and_trim(self, _):
        frame = np.zeros((540,960,3), np.uint8)
        bg = np.full(frame.shape[:2], 220, np.uint8)
        cv.circle(frame, (300,200), 3, (75,60,235), -1)
        frame[187:193,292:308] = (10,150,190)
        frame[206:235,295:300] = (220,220,220)
        frame[206:235,295] = (245,220,170)
        self.assertEqual(lamp(frame, background=bg), (600,400))
        frame[220:235] = 0
        self.assertIsNone(lamp(frame, background=bg))
