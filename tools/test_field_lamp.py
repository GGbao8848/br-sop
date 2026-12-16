import unittest
from unittest.mock import patch
import numpy as np
from lamp_signal import pulse
import live_sop


class LampTests(unittest.TestCase):
    box=np.array([10.,10.,60.,190.])

    def sequence(self, on=range(-10,11), width=4, drift=0):
        rows=[]
        for i in range(-20,21):
            image=np.zeros((210,100,3),np.uint8)
            if i in on:
                x=33+i*drift
                image[101:105,x:x+width]=(145,160,245)
            rows.append((i*.04,1000+40*i,image))
        return rows

    def test_small_flash(self):
        self.assertEqual(pulse(self.sequence(),0,self.box)["stable_frames"],9)

    def test_static_or_partial_or_moving(self):
        for rows in (self.sequence(range(-20,21)),self.sequence(range(-20,7)),
                     self.sequence(range(-4,21)),self.sequence(range(-1,2)),
                     self.sequence(width=20),self.sequence(range(-5,6),drift=2)):
            self.assertIsNone(pulse(rows,0,self.box))

    def test_drop_and_recording_boundary(self):
        rows=self.sequence()
        self.assertIsNone(pulse(rows[:12]+rows[13:],0,self.box))
        self.assertIsNone(pulse(rows[10:],0,self.box))
        self.assertIsNone(pulse(rows[:-10],0,self.box))

    def test_two_spots(self):
        rows=self.sequence()
        for _,_,img in rows:
            img[116:120,29:33]=(120,125,230)
        self.assertIsNone(pulse(rows,0,self.box))

    def test_no_bypass(self):
        rows=self.sequence()
        models={v:unittest.mock.Mock() for v in live_sop.VIEWS}
        frames={v:[r[2] for r in rows[16:25]] for v in models}
        points=np.zeros((2,2,2))
        def locate(loc,v,img):
            return (points if v=="side" else points[0]),80
        with patch.object(live_sop,"register",locate), \
             patch.object(live_sop,"inspect_view",return_value=([self.box]*9,0)), \
             patch.object(live_sop,"LABELS",["P01","N01"]),patch.object(live_sop,"COUNT",1):
            for key,hits,votes in [("unknown",[],9),("other",[1],9),("P01",[0],8),("P01",[0],9)]:
                event=dict(state="unknown")
                with patch.object(live_sop,"associate",return_value=(key,hits,[votes])):
                    live_sop.judge(models,frames,event,[],rows,0.)
                self.assertEqual(event["state"]=="hit",key=="P01" and votes==9)
            event=dict(state="unknown",offset_ms=None)
            live_sop.evaluate_event(models,event,dict.fromkeys(models,0.),dict.fromkeys(models,rows),set())
            self.assertEqual(event["state"],"unknown")
