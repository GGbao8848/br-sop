import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import live_sop as live
from lamp_signal import demo_light


class DemoTests(unittest.TestCase):
    def test_edge_glare_keeps_two_view_removal_gate(self):
        img=np.full((1080,1920,3),(100,115,88),np.uint8)
        img[240:690,1140:1170]=(116,115,90)
        self.assertTrue(live.table_visible("side",img))
        state=live.Changeover()
        state.waiting=False
        metal=np.full_like(img,155)
        for i in range(14):
            self.assertIsNone(state.table("side",i*.12,img))
            self.assertIsNone(state.table("top",i*.12,metal))
        img[240:690,1140:1170]=155
        self.assertFalse(live.table_visible("side",img))

    def test_extra_range_only_in_demo(self):
        t=np.arange(180)*.04
        y=np.random.default_rng(4).normal(size=len(t))
        side=np.c_[t,y]
        top=np.c_[t,np.roll(y,11)]
        with patch.object(live,"DEMO",False):
            self.assertIsNone(live.align(side,top,6.))
        with patch.object(live,"DEMO",True):
            self.assertAlmostEqual(live.align(side,top,6.)[0],.44)
            self.assertIsNone(live.align(side,top[:5],6.))

    def test_demo_light_size(self):
        img=np.zeros((200,80,3),np.uint8)
        box=[10,10,60,190]
        img[90:93,35:38]=(125,150,210)
        self.assertTrue(demo_light(img,box))
        img[75:125,20:50]=(125,150,210)
        self.assertFalse(demo_light(img,box))

    def test_reference_not_inherited(self):
        loc=SimpleNamespace(prior=object(),keyframe=object(),wide_fit=lambda image:None)
        with patch.object(live,"DEMO",True):
            live.reset_side_reference(loc,np.zeros((100,100,3),np.uint8))
        self.assertIsNone(loc.keyframe)
        self.assertIsNone(loc.prior)
