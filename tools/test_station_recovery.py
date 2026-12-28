"""Durability, round isolation, overload and report recovery regressions."""
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from field_events import Piece, Session, recover_sessions
from lamp_demo import LampLive
from station_runtime import Action, Lifecycle, Phase


def hit():
    return dict(state="hit",geometry="P01",joint="P01",reason="")


class StationRecovery(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.root = self.home/"shift"
        self.root.mkdir()

    def test_dead_writer_reprojects_once_and_does_not_reopen(self):
        # Exit after COMMIT but before even one screenshot or report is written.
        code = """
import os, sys
from pathlib import Path
from field_events import Piece, Session
session = Session(Path(sys.argv[1]),0.)
session.ledger.begin_shift()
piece = Piece(session,1)
piece.commit(dict(geometry="P01",state="hit",joint="P01",reason=""), "last")
os._exit(23)
"""
        child=subprocess.run([sys.executable,"-c",code,str(self.root)],
                             cwd=Path(__file__).parent, timeout=30)
        self.assertEqual(child.returncode,23)
        self.assertEqual(recover_sessions(self.home),[self.root])
        piece=self.root/"piece-0001"
        result=json.loads((piece/"summary.json").read_text(encoding="utf8"))
        self.assertEqual(result["checked"],["P01"])
        self.assertTrue(result["needs_review"])
        self.assertEqual(result["status"],"中断归档")
        self.assertEqual(result["events"][0]["evidence_status"],"missing")
        self.assertIn("P01",(piece/"review.html").read_text(encoding="utf8"))
        self.assertEqual(recover_sessions(self.home),[])
        with self.assertRaises(FileExistsError):Session(self.root,0.)

    def test_active_writer_untouched_and_repeated_identity_rejected(self):
        session=Session(self.root,0.)
        piece=Piece(session,1)
        self.assertFalse(recover_sessions(self.home))
        self.assertTrue(session.ledger.marker.exists())
        piece.commit(hit(),"one")
        with self.assertRaises(sqlite3.IntegrityError):
            piece.commit(hit(),"one")
        with session.ledger.transaction() as db:
            self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0],"wal")
            for name in ("point_results","inspection_events","evidence"):
                self.assertEqual(db.execute("SELECT count(*) FROM "+name).fetchone()[0],1)

    def test_io_failure_inside_transaction_rolls_back_every_table(self):
        session=Session(self.root,0.)
        piece=Piece(session,1)
        with session.ledger.transaction() as db:
            db.execute("""CREATE TRIGGER fail_evidence BEFORE INSERT ON evidence BEGIN
                SELECT RAISE(ABORT,'disk full injection'); END""")
        with self.assertRaises(sqlite3.IntegrityError):
            piece.commit(hit())
        self.assertFalse(piece.checked)
        with session.ledger.transaction() as db:
            for table in ("inspection_events","point_results","evidence"):
                self.assertEqual(db.execute("SELECT COUNT(*) FROM "+table).fetchone()[0],0)
            db.execute("DROP TRIGGER fail_evidence")
        self.assertEqual(piece.commit(hit())[0],{"P01"})

    def live_piece(self):
        live=LampLive()
        live.start(Session(self.root,0.))
        self.addCleanup(lambda:live.stop().wait(5) if live.session else None)
        piece=live.piece=Piece(live.session,1)
        live.change.loading(True)
        live.change.loaded()
        return live,piece

    def test_failed_commit_never_lights(self):
        live,piece=self.live_piece()
        with patch.object(live,"evaluate",return_value=(hit(),{},[])), \
             patch.object(piece.session.ledger,"commit",side_effect=sqlite3.OperationalError("disk")):
            live.slots.acquire()
            live.enqueue_event(1.,None,False,{},None)
            live.tasks.join()
        self.assertFalse(live.checked)
        self.assertTrue(live.change.hold)
        self.assertTrue(live.feedback.empty())
        self.assertEqual(live.metrics()["counts"]["decision_errors"],1)

    def test_image_failure_preserves_committed_point_and_reports_missing_media(self):
        live,piece=self.live_piece()
        with patch.object(live,"evaluate",return_value=(hit(),{},[])), \
             patch.object(piece,"screenshots",side_effect=OSError("disk")):
            live.slots.acquire()
            live.enqueue_event(1.,None,False,{},None)
            live.tasks.join()
            live.archives.join()
        self.assertEqual(live.checked,{"P01"})
        self.assertTrue(live.stop().wait(5))
        data=json.loads((piece.out/"summary.json").read_text(encoding="utf8"))
        self.assertEqual(data["checked"],["P01"])
        self.assertTrue(data["needs_review"])
        self.assertEqual(data["events"][0]["evidence_status"],"failed")

    def test_foreign_action_and_closed_round_rejected(self):
        live,piece=self.live_piece()
        other=Piece(live.session,2)
        with self.assertRaises(ValueError):
            live.process(other,1.,None,False,{},None,Action.new(piece))
        event=hit()
        piece.commit(event)
        with self.assertRaises(ValueError):other.screenshots(event,{})
        with self.assertRaises(ValueError):other.save(event)
        with self.assertRaises(ValueError):other.complete_clip(event,None,None)
        other.end=other.session.stamp(2.)
        other.publish()
        with self.assertRaises(ValueError):other.commit(hit())
        self.assertFalse(other.checked)

    def test_frozen_state_requires_validated_removal(self):
        class Gate(Lifecycle):
            def reset_proof(self):pass
        phase=Gate()
        with self.assertRaises(ValueError):phase.loaded()
        phase.loading(True)
        phase.loaded()
        phase.complete()
        self.assertEqual(phase.phase,Phase.COMPLETE)
        phase.removing(True)
        phase.removing(False)
        self.assertEqual(phase.phase,Phase.COMPLETE)
        phase.fault()
        phase.loading(True)
        phase.removing(False)
        self.assertEqual(phase.phase,Phase.FROZEN)
        phase.removed()
        self.assertTrue(phase.waiting)

    def test_replay_waits_for_media_and_preserves_evidence(self):
        import threading
        live,piece=self.live_piece()
        live.offline_replay=True
        for _ in range(3):
            self.assertTrue(live.media.acquire(blocking=False))
        persisted=threading.Event()
        with patch.object(live,"evaluate",return_value=(hit(),{},[])), \
             patch.object(live,"persist",side_effect=lambda *args:persisted.set()):
            live.slots.acquire()
            live.enqueue_event(1.,None,False,{},None)
            try:
                live.feedback.get(timeout=5)
                self.assertFalse(persisted.is_set())
            finally:
                for _ in range(3):live.media.release()
            self.assertTrue(persisted.wait(5))
        self.assertNotIn("media_overload",live.metrics()["counts"])

    def test_saturated_media_lane_does_not_take_inference_permits(self):
        live,piece=self.live_piece()
        for _ in range(3):
            self.assertTrue(live.media.acquire(blocking=False))
        with patch.object(live,"evaluate",side_effect=lambda *args:(hit(),{},[])):
            for i in range(6):
                self.assertTrue(live.slots.acquire(timeout=1))
                live.enqueue_event(float(i),None,False,{},None)
                live.tasks.join()
        self.assertEqual(live.checked,{"P01"})
        self.assertEqual(live.metrics()["counts"]["media_overload"],6)
        self.assertTrue(live.stop().wait(5))
        result=json.loads((piece.out/"summary.json").read_text(encoding="utf8"))
        self.assertTrue(result["needs_review"])
        self.assertEqual(len(result["events"]),6)
        self.assertEqual([e["state"] for e in result["events"]],["hit"]+["repeat"]*5)
        self.assertTrue(all(e["evidence_status"]=="failed" for e in result["events"]))
