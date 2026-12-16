"""No cameras, trained models, or production images required."""
import json
import tempfile
import time
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from field_events import Piece, Session
from live_sop import Changeover, Live, VIEWS, window, table_visible


class Streaming(unittest.TestCase):
    def test_record_queue_preserves_order(self):
        from field_station import Recorder
        release=threading.Event()
        written=[]
        def slow(frame):
            release.wait(3)
            written.append(frame)
        with tempfile.TemporaryDirectory() as tmp,patch("field_station.cv.VideoWriter") as writer:
            writer.return_value.write.side_effect=slow
            rec=Recorder(Path(tmp),0,"side")
            try:
                for i in range(5):rec.write(i,i*.04,40*i)
                self.assertEqual(written,[])
            finally:
                release.set()
                rec.close()
            self.assertEqual(written,list(range(5)))
            self.assertEqual(len((Path(tmp)/"side_clock.csv").read_text().splitlines()),6)

    def test_blocked_archive_does_not_delay_decisions(self):
        release=threading.Event()
        def slow(*args):
            release.wait(4)
        def identify(models,event,*args):
            event.update(geometry="P01",joint="P01",state="hit",reason="")
        with tempfile.TemporaryDirectory() as tmp,patch("live_sop.evaluate_event",identify), \
             patch("live_sop.write_clip",side_effect=slow):
            live=Live()
            session=Session(Path(tmp),0)
            piece=live.piece=Piece(session,1)
            live.session=session
            empty={v:[] for v in VIEWS}
            try:
                for i in range(2):
                    live.slots.acquire()
                    live.tasks.put(("event",piece,i,set(),False,empty,empty))
                self.assertEqual(live.feedback.get(timeout=2)[1],"hit")
                self.assertEqual(live.feedback.get(timeout=2)[1],"repeat")
                self.assertEqual(live.checked,{"P01"})
                done=live.stop()
                self.assertFalse(done.wait(.05))
            finally:release.set()
            self.assertTrue(done.wait(5))
            self.assertEqual([e["state"] for e in piece.events],["hit","repeat"])

    def test_top_clock_lead_does_not_split_side_pulse(self):
        live=Live()
        live.last_packet["side"]=(12.,1000,10.)
        self.assertFalse(live.side_stalled(12.047))
        self.assertTrue(live.side_stalled(12.501))

    @patch("live_sop.COUNT",11)
    def test_removal_needs_two_clear_views_and_stable_return(self):
        change=Changeover()
        pose=np.zeros((11,2))
        blank=np.full((1080,1920,3),(44,64,30),np.uint8)
        part=np.full_like(blank,150)
        for t in range(15):
            for v in VIEWS:self.assertIsNone(change.table(v,t/10,blank))
        self.assertTrue(change.waiting)
        for v in VIEWS:change.pose(v,2,part,pose)
        change.pose("side",2.6,part,pose)
        self.assertEqual(change.pose("top",2.6,part,pose),"loaded")
        change.reset_proof()
        for i in range(20):
            self.assertIsNone(change.table("side",3+i*.1,blank))
            self.assertIsNone(change.table("top",3+i*.1,part))
        change.fault()
        self.assertFalse(change.waiting)
        self.assertTrue(change.hold)
        actions=[change.table(v,5+i*.1,blank) for i in range(12) for v in VIEWS]
        self.assertEqual(actions.count("removed"),1)
        self.assertTrue(change.waiting)
        for v in VIEWS:self.assertIsNone(change.pose(v,7,part,pose))
        self.assertIsNone(change.pose("side",7.6,part,pose))
        self.assertIsNone(change.pose("top",7.6,part,pose+35))
        self.assertEqual(change.pose("top",8.2,part,pose+35),"loaded")
        self.assertFalse(change.waiting)

    def test_blank_and_occlusion(self):
        for v in VIEWS:
            for color,expected in [((44,64,30),True),((0,0,0),False),((150,150,150),False)]:
                self.assertEqual(table_visible(v,np.full((1080,1920,3),color,np.uint8)),expected)

    def test_gap(self):
        seq=[(i*.04,i*40+1,i) for i in range(9)]
        self.assertEqual(window(seq,.16),list(range(9)))
        seq[7]=(.28,401,7)
        self.assertIsNone(window(seq,.16))

    def test_per_piece_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            s=Session(Path(tmp),0)
            a=Piece(s,1)
            b=Piece(s,2)
            with patch("field_events.LABELS",["P01"]),patch("field_events.COUNT",1):
                for piece in [a,a,b]:
                    piece.save(dict(geometry="P01",state="hit"))
                a.save(dict(geometry="unknown",state="unknown",joint="P01"))
                self.assertEqual([r["state"] for r in a.events],["hit","repeat","unknown"])
                self.assertEqual(b.events[0]["state"],"hit")
                self.assertIn("piece-0002",(s.out/"review.html").read_text(encoding="utf8"))
                self.assertEqual(json.loads((a.out/"summary.json").read_text(encoding="utf8"))["missing"],[])

    @patch("live_sop.COUNT",11)
    def test_stop_drains_trailing_action_and_resets(self):
        with tempfile.TemporaryDirectory() as tmp,patch("live_sop.Model",return_value=SimpleNamespace(loc=SimpleNamespace())), \
                patch("live_sop.write_clip",side_effect=OSError("test")):
            live=Live()
            start=time.monotonic()
            live.start(Session(Path(tmp),start))
            img=np.zeros((1080,1920,3),np.uint8)
            img[55:60,56:68,2]=255
            self.assertIsNone(live.piece)
            for at in (start,start+.6):
                for v in VIEWS:live.observe(v,at,img,[],np.zeros((11,2)),True)
            start+=.6
            live.observe("side",start,img,np.array([[40,0,90,115],[100,0,120,110]])/1.5,None,False)
            for i in range(5):
                for v in VIEWS:live.submit(v,img,start+i*.04,i*40+1,i)
            self.assertTrue(live.stop().wait(5))
            piece=live.piece
            self.assertEqual(len(piece.events),1)
            self.assertTrue((piece.out/"0001-side.jpg").is_file())
            self.assertTrue((piece.out/"0001-top.jpg").is_file())
            self.assertEqual(piece.events[0]["state"],"unknown")
            self.assertTrue(piece.issues)
            self.assertFalse(live.checked)


if __name__=="__main__":unittest.main()
