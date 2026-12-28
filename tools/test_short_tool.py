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

    def test_display_axis_rejects_movement_and_lost_lamp(self):
        from lamp_demo import display_axis_point
        import cv2 as cv
        boxes = np.array([[10,265,182,389]]*3)
        frames = [np.zeros((440,300,3),np.uint8) for _ in range(9)]
        points = np.float32([[201,379],[268,360]])
        for index in (2,3,4):
            frame=frames[index]
            cv.circle(frame,(130,325),3,(0,0,230),-1)
            corners=cv.boxPoints(((151,342),(30,13),37)).astype(np.int32)
            cv.fillConvexPoly(frame,corners,(240,195,150))
        self.assertEqual(display_axis_point(points,boxes,frames),0)
        self.assertIsNone(display_axis_point(points+60,boxes,frames))
        shifted=boxes.copy()
        shifted[2,2]+=24
        self.assertIsNone(display_axis_point(points,shifted,frames))
        frames[3][320:330,125:135]=0
        self.assertIsNone(display_axis_point(points,boxes,frames))

    def test_two_missing_frames_bridge_only_stationary_light(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from lamp_demo import LampLive
        from lamp_spot import LampSettings
        def run(shift, enabled):
            live=LampLive()
            live.settings=LampSettings(gap=100)
            with patch("camera_profile.current",return_value=SimpleNamespace(short_diagonal=enabled)), \
                    patch("lamp_demo.lamp",side_effect=[(100,300)]*4+[None,None]+[(100+shift,300)]*4):
                for i in range(10):live.read_lamp(None,i*.04,i*.04)
            live.queue_light()
            return len(live.pending)
        self.assertEqual(run(1,True),1)
        self.assertEqual(run(25,True),2)
        self.assertEqual(run(1,False),2)
