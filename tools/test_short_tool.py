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
