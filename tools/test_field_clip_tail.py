"""Check that only the decision window is needed to display a hit."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

from field_events import Piece, Session
from lamp_demo import LampLive
from live_sop import ClipWindow, VIEWS


class ClipTailTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.live = live = LampLive()
        live.start(Session(Path(folder.name), 0.))
        self.piece = live.piece = Piece(live.session, 1, point_order=("P01", "P02"))
        live.change.loading(True); live.change.loaded()
        live.models = {"top": None}
        self.saved = []
        self.started = threading.Event()
        self.release = threading.Event()
        self.enterContext(patch("lamp_demo.lamp", return_value=None))
        self.enterContext(patch("lamp_demo.table_visible", return_value=False))
        self.enterContext(patch("live_sop.write_clip", side_effect=self.encode))
        self.decide = self.enterContext(patch("lamp_demo.decide", side_effect=self.identify))
        self.addCleanup(self.cleanup)

    def cleanup(self):
        self.release.set()
        if self.live.session:
            self.assertTrue(self.live.stop().wait(5))

    def identify(self, model, frames, event, scene=None):
        event.update(state="hit", joint="P01", geometry="P01")
        return ""

    def encode(self, path, pairs):
        self.saved.append(pairs)
        self.started.set()
        self.release.wait(5)

    def feed(self, first, end, views=VIEWS):
        for i in range(first, end):
            for v in views:
                self.live.feed(v, np.full((8, 8, 3), i, np.uint8), i*.04, i*40+1, i)

    def trigger(self):
        self.feed(0, 29)
        self.live.pending.append((1., ([100, 100], 6), False))
        self.feed(29, 30, ["side"])
        self.assertFalse(self.live.checked)
        self.feed(29, 30, ["top"])
        self.assertEqual(self.live.feedback.get(timeout=3), (self.piece, "hit"))
        self.assertEqual(self.live.checked, {"P01"})
        self.live.tasks.join()
        self.live.archives.join()
        self.assertFalse(self.started.is_set())
        self.assertTrue((self.piece.out/"0001-side.jpg").exists())
        self.assertNotIn("clip", self.piece.events[0])

    def test_green_before_tail_and_stop_drains(self):
        self.trigger()
        self.feed(30, 49)
        self.assertTrue(self.started.wait(3))
        done = self.live.stop()
        self.assertFalse(done.wait(.05))
        self.release.set()
        self.assertTrue(done.wait(5))
        self.assertEqual([[int(f[0,0,0]) for f in pair] for pair in self.saved[0]],
                         [[i, i] for i in range(3,48)])
        data = json.loads((self.piece.out/"summary.json").read_text(encoding="utf8"))
        self.assertEqual(data["events"][0]["clip"], "0001.mp4")
        self.assertFalse(data["issues"])

    def test_removal_never_borrows_next_round(self):
        self.trigger()
        live = self.live
        with live.lock:
            live.finish_piece("离台归档", 1.2)
            live.clear(1.2)
            live.piece = Piece(live.session, 2, 1.2)
        self.feed(30, 49)
        self.release.set()
        self.assertTrue(live.stop().wait(5))
        self.assertFalse(live.checked)
        self.assertEqual(self.piece.events[0]["clipMissing"], dict(side=18, top=18))
        self.assertTrue(all(pair == [None,None] for pair in self.saved[0][-18:]))
        self.assertFalse(live.piece.events)

    def test_fault_while_collecting_closes_only_tail(self):
        self.trigger()
        self.live.fault("side", 1.2, "断流")
        self.assertTrue(self.started.wait(3))
        self.assertEqual(self.live.checked, {"P01"})
        self.assertEqual(self.saved[0][-1], [None, None])

    def test_truncated_decision_cannot_pass(self):
        self.feed(0, 29)
        self.live.pending.append((1., ([100, 100], 6), False))
        self.release.set()
        self.assertTrue(self.live.stop().wait(5))
        self.decide.assert_not_called()
        self.assertFalse(self.live.checked)
        self.assertEqual(self.piece.events[0]["state"], "unknown")

    def test_second_decision_and_screenshots_during_blocked_encoding(self):
        self.trigger()
        self.feed(30, 49)
        self.assertTrue(self.started.wait(3))
        self.live.pending.append((1.76, ([110, 105], 6), False))
        self.feed(49, 50)
        self.assertEqual(self.live.feedback.get(timeout=2), (self.piece, "repeat"))
        self.live.tasks.join()
        self.live.archives.join()
        self.assertTrue((self.piece.out/"0002-top.jpg").exists())
        self.assertFalse(self.release.is_set())
        self.feed(50, 68)
        self.release.set()
        self.assertTrue(self.live.stop().wait(5))
        self.assertEqual([e["clip"] for e in self.piece.events], ["0001.mp4", "0002.mp4"])
        self.assertEqual([int(pairs[22][0][0,0,0]) for pairs in self.saved], [25, 44])

    def test_partial_tail_at_stop_is_explicit_and_keeps_decision(self):
        self.trigger()
        self.release.set()
        self.assertTrue(self.live.stop().wait(5))
        self.assertEqual(self.piece.checked, {"P01"})
        data = json.loads((self.piece.out/"summary.json").read_text(encoding="utf8"))
        self.assertTrue(data["needs_review"])
        self.assertEqual(data["events"][0]["clipMissing"], {"side": 18, "top": 18})

    def test_clip_error_is_reported_without_losing_green(self):
        self.trigger()
        with patch("live_sop.write_clip", side_effect=OSError("disk")):
            self.feed(30, 49)
            self.assertTrue(self.live.stop().wait(5))
        self.assertEqual(self.piece.checked, {"P01"})
        self.assertIn("片段写入失败", self.piece.issues)
        self.assertNotIn("clip", self.piece.events[0])

    def test_shifted_top_frames_keep_the_original_alignment(self):
        # Two frames of top clock skew. Changing the source buffers after
        # sealing must not move the selected clip centre.
        clip = ClipWindow(1., .08)
        buffers = {v: [(i*.04, 40*i+1, i) for i in range(50)] for v in VIEWS}
        self.assertFalse(clip.collect(buffers))
        buffers["top"].append((2., 2001, 50))
        self.assertTrue(clip.collect(buffers))
        buffers["top"].clear()
        self.release.set()
        self.assertFalse(any(clip.encode(None).values()))
        frames = self.saved[0]
        self.assertEqual([dict(zip(VIEWS,frames[i])) for i in (0,22,44)],
                         [dict(side=i,top=i+2) for i in (3,25,47)])

    def test_fault_during_inference_retains_evidence_without_credit(self):
        began = threading.Event()
        release = threading.Event()

        def late(*args):
            began.set()
            release.wait(3)
            return self.identify(*args)

        self.decide.side_effect = late
        self.feed(0, 29)
        self.live.pending.append((1., ([100, 100], 6), False))
        self.feed(29, 30)
        try:
            self.assertTrue(began.wait(2))
            self.live.fault("top", 1.2, "interruption")
        finally:
            release.set()
            self.release.set()
        self.assertTrue(self.live.stop().wait(5))
        self.assertFalse(self.live.checked)
        self.assertFalse(self.piece.checked)
        self.assertEqual(self.piece.events[0]["state"], "unknown")
        self.assertIn("topFile", self.piece.events[0])

    def test_gap_before_decision_discards_pending_candidate(self):
        self.feed(0, 28)
        self.live.pending.append((1., ([100,100], 6), False))
        self.live.fault("top", 1.12, "断流")
        self.release.set()
        self.assertTrue(self.live.stop().wait(5))
        self.assertFalse(self.live.checked)
        self.assertFalse(self.piece.events)
        self.decide.assert_not_called()
