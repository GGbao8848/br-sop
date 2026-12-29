import unittest
import numpy as np
from tool_arrival import Arrival, visible_tools


class ArrivalTests(unittest.TestCase):
    def test_two_tools_are_transient(self):
        a = Arrival()
        both = {"黑": 3, "蓝": 7}
        self.assertEqual(a.update(1, both), {})
        self.assertEqual(a.update(1.2, both), both)
        self.assertEqual(a.update(1.4, {"黑":3, "蓝":10}), {"黑":3})
        self.assertEqual(a.update(1.6, {}), {})
        self.assertEqual(a.update(1.8, both), {})
        self.assertEqual(a.update(3, both), {})

    def test_blank_frames_and_missing_pose(self):
        img = np.zeros((1080,1920,3), np.uint8)
        self.assertEqual(visible_tools(img,None,11), {})
        self.assertEqual(visible_tools(img,np.array([[800,600],[1250,450]]),2), {})
