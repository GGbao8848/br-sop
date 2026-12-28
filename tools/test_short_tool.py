import unittest
import numpy as np
from lamp_demo import short_diagonal_point


class ShortToolTests(unittest.TestCase):
    def test_requires_red_on_all_three_frames_and_unique_point(self):
        frames = [None]*9
        boxes = [[100,200,170,270]]*3
        pts = np.float32([[195,270],[240,285]])
        for i in (1,4,7):
            frames[i] = np.zeros((320,320,3),np.uint8)
            frames[i][210:215,130:134,2] = 210
        self.assertEqual(short_diagonal_point(pts,boxes,frames),0)
        self.assertIsNone(short_diagonal_point(np.float32([[195,270],[197,270]]),boxes,frames))
        self.assertIsNone(short_diagonal_point(pts+50,boxes,frames))
        frames[4][:] = 0
        self.assertIsNone(short_diagonal_point(pts,boxes,frames))

    def test_horizontal_grip_requires_display_direction(self):
        frames = [None]*9
        boxes = [[8,230,172,333]]*3
        points = np.float32([[199,320],[268,320]])
        for index in (1,4,7):
            frame = np.zeros((360,320,3),np.uint8)
            frame[286:291,114:119,2] = 255
            frame[292:306,130:146] = (245,210,150)
            frames[index] = frame
        self.assertEqual(short_diagonal_point(points,boxes,frames),0)
        self.assertIsNone(short_diagonal_point(points+40,boxes,frames))
        frames[4][292:306,130:146] = 0
        self.assertIsNone(short_diagonal_point(points,boxes,frames))
        frames[4][292:306,80:96] = (245,210,150)
        self.assertIsNone(short_diagonal_point(points,boxes,frames))
