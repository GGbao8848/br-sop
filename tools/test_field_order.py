"""Order is applied to validated events, not detector guesses or UI tiles."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import openvino as ov

import field_events
import field_station
import lamp_demo
from field_events import Piece, Session


TARGETS = ["P01", "P02", "P03"]


class OrderTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.session = Session(Path(folder.name), 0.)
        for module in (lamp_demo, field_events):
            self.enterContext(patch.multiple(module, COUNT=3, LABELS=TARGETS + ["N01"]))

    def test_unordered_shift_preserves_validation_and_resets_on_new_piece(self):
        piece = Piece(self.session, 1, point_order=None)
        for key, state, expected in [
            ("P03", "hit", "hit"), ("P03", "hit", "repeat"),
            ("P01", "unknown", "unknown"), ("N01", "other", "other"),
            ("P02", "hit", "hit"),
        ]:
            event = dict(state=state, geometry=key)
            piece.decided, info = piece.check_action(event)
            self.assertEqual(event["state"], expected)
            self.assertEqual(info, {})
            self.assertIsNone(piece.next_target(piece.decided))
        self.assertEqual(piece.decided, {"P03", "P02"})
        new = Piece(self.session, 2, point_order=None)
        self.assertFalse(new.decided)
        self.assertEqual(new.check_action(dict(state="hit", geometry="P03"))[0], {"P03"})

    def test_default_and_custom_order(self):
        self.assertEqual(lamp_demo.target_order(), tuple(TARGETS))
        order = lamp_demo.target_order("p02, P01,P03")
        piece = Piece(self.session, 1, point_order=order)
        for key, state in [("P01", "out_of_order"), ("P02", "hit"), ("P01", "hit")]:
            event = dict(state="hit", geometry=key)
            piece.decided, _ = piece.check_action(event)
            self.assertEqual(event["state"], state)
        self.assertEqual(piece.next_target(piece.decided), "P03")

    def test_no_partial_duplicate_or_unknown_config(self):
        for value in ("", "P01,P02", "P01,P01,P03", "P01,P02,N01", "P01,P02,P03,"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                lamp_demo.target_order(value)

    def test_unordered_mode_keeps_original_behavior(self):
        piece = Piece(self.session, 1)
        event = dict(state="hit", geometry="P03")
        self.assertEqual(piece.check_action(event), ({"P03"}, {}))
        self.assertNotIn("expected", event)

    def test_full_order_rejects_skips_without_caching_and_archives_evidence(self):
        live = lamp_demo.LampLive()
        live.start(self.session)
        piece = live.piece = Piece(self.session, 1, point_order=live.point_order)
        cases = [
            # observation, detector result, decision, next expected
            ("P03","hit","out_of_order","P01"),
            ("P01","unknown","unknown","P01"),
            ("N01","other","other","P01"),
            ("N01","hit","unknown","P01"),
            ("P01","hit","hit","P02"),
            ("P01","hit","repeat","P02"),
            ("P03","hit","out_of_order","P02"),
            ("P02","hit","hit","P03"),
            ("P03","hit","hit",None),
            ("P03","hit","repeat",None),
        ]
        def evaluate(piece, at, *args):
            code, state, _, _ = cases[at]
            return dict(geometry=code, joint=code, state=state, reason=""), {}, []
        with patch.object(live, "evaluate", evaluate), patch("live_sop.write_clip"):
            for i, (_, _, state, expected) in enumerate(cases):
                self.assertTrue(live.slots.acquire(timeout=5))
                live.tasks.put(("event", piece, i, None, False, {}, {}))
                self.assertEqual(live.feedback.get(timeout=5), (piece, state))
                self.assertEqual(piece.next_target(live.checked), expected)
                self.assertEqual(live.checked, set(TARGETS[:TARGETS.index(expected)]) if expected else set(TARGETS))
                if state == "out_of_order":
                    self.assertIn(expected, live.note)
                    self.assertIn("P03", live.note)
            self.assertTrue(live.stop().wait(5))
        data = json.loads((piece.out/"summary.json").read_text(encoding="utf8"))
        self.assertEqual(data["point_order"], TARGETS)
        self.assertEqual(data["checked"], TARGETS)
        self.assertEqual(data["order_errors"], 2)
        self.assertTrue(data["needs_review"])  # correcting a skipped point never erases evidence
        self.assertIsNone(data["next_expected"])
        self.assertEqual([e["state"] for e in data["events"]], [c[2] for c in cases])
        self.assertIn("跳号", (piece.out/"review.html").read_text(encoding="utf8"))
        actions = [r for r in map(json.loads, (self.session.out/"timeline.jsonl").read_text(
            encoding="utf8").splitlines()) if r["kind"] == "action"]
        self.assertEqual([r["expected"] for r in actions], ["P01"] + [c[3] for c in cases[:-1]])
        self.assertEqual([r["next_expected"] for r in actions], [c[3] for c in cases])

    def test_eleven_targets_advance_exactly_once_without_wrap(self):
        targets = [f"P{i:02}" for i in range(1,12)]
        with patch.multiple(lamp_demo, COUNT=11, LABELS=targets+["N01"]):
            order = lamp_demo.target_order()
        piece = Piece(self.session, 1, point_order=order)
        for expected in targets:
            self.assertEqual(piece.next_target(piece.decided), expected)
            event = dict(geometry=expected, state="hit")
            piece.decided, _ = piece.check_action(event)
            self.assertEqual(event["state"], "hit")
        self.assertIsNone(piece.next_target(piece.decided))
        event = dict(geometry="P01", state="hit")
        piece.decided, _ = piece.check_action(event)
        self.assertEqual(event["state"], "repeat")
        self.assertEqual(piece.decided, set(targets))

    def test_delayed_previous_piece_cannot_advance_current_piece(self):
        live = lamp_demo.LampLive()
        live.start(self.session)
        previous = Piece(self.session, 1, point_order=live.point_order)
        current = live.piece = Piece(self.session, 2, point_order=live.point_order)
        result = dict(geometry="P01", joint="P01", state="hit", reason="")
        with patch.object(live, "evaluate", return_value=(result,{},[])), patch("live_sop.write_clip"):
            self.assertTrue(live.slots.acquire(timeout=5))
            live.process(previous,1.,None,False,{}, {})
            self.assertEqual(previous.decided, {"P01"})
            self.assertEqual(current.next_target(live.checked), "P01")
            self.assertFalse(current.decided)
            self.assertTrue(live.feedback.empty())
            self.assertTrue(live.stop().wait(5))

    def test_incomplete_changeover_and_resume(self):
        live = lamp_demo.LampLive()
        live.start(self.session)
        metal = np.full((1080,1920,3), 150, np.uint8)
        green = np.full_like(metal, (44,64,30))
        def load(at):
            for t in (at, at+.5):
                live.last_at = t
                live.last_packet = {v:(t,1,t) for v in ("top","side")}
                live.observe("top",t,metal,[],np.zeros((3,2)),True)
        load(1.)
        first = live.piece
        self.assertEqual(first.point_order, tuple(TARGETS))
        def action(piece, code):
            result = dict(geometry=code, joint=code, state="hit", reason="")
            with patch.object(live,"evaluate",return_value=(result,{},[])):
                self.assertTrue(live.slots.acquire(timeout=5))
                live.process(piece,live.last_at,None,False,{}, {})
        with patch("live_sop.write_clip"):
            action(first,"P01")
            live.fault("side",2.,"停流")
            load(2.1)
            self.assertIs(live.piece, first)
            self.assertEqual(first.next_target(live.checked), "P02")
            for i in range(30):
                for view in ("side", "top"):
                    live.feed(view,green,2.64+i*.04,41+i*40,i)
            self.assertIsNone(live.piece)
            live.tasks.join()
            live.archives.join()
            data = json.loads((first.out/"summary.json").read_text(encoding="utf8"))
            self.assertEqual(data["checked"], ["P01"])
            self.assertTrue(data["incomplete"])
            self.assertEqual(data["missing"], ["P02","P03"])
            load(4.)
            second = live.piece
            self.assertIsNot(first, second)
            self.assertFalse(live.checked)
            action(second,"P02")
            self.assertEqual(live.last_state, "out_of_order")
            self.assertEqual(second.next_target(live.checked), "P01")
            self.assertTrue(live.stop().wait(5))

    def test_wrong_order_still_requires_review_after_correction(self):
        piece = Piece(self.session, 1, point_order=tuple(TARGETS))
        for key in ["P02"] + TARGETS:
            event = dict(state="hit", geometry=key)
            piece.decided, _ = piece.check_action(event)
            piece.save(event)
        data = json.loads((piece.out/"summary.json").read_text(encoding="utf8"))
        self.assertEqual(data["missing"], [])
        self.assertEqual(data["order_errors"], 1)
        self.assertTrue(data["needs_review"])


class DetectorTests(unittest.TestCase):
    def test_only_one_model_in_the_configured_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)/"tool_detection"
            with self.assertRaisesRegex(ValueError,"onnx"):
                lamp_demo.detector_file(directory)
            directory.mkdir()
            (directory/"backups").mkdir()
            (directory/"backups"/"old.onnx").touch()
            (directory/"notes.txt").touch()
            with self.assertRaisesRegex(ValueError,"onnx"):
                lamp_demo.detector_file(directory)
            model=directory/"yellow_tool_20261217.onnx"
            model.touch()
            self.assertEqual(lamp_demo.detector_file(directory), model)
            renamed=model.rename(directory/"tool-B_20270102.ONNX")
            self.assertEqual(lamp_demo.detector_file(directory), renamed)
            model.touch()
            with self.assertRaises(ValueError) as error:
                lamp_demo.detector_file(directory)
            for name in (model.name,renamed.name):
                self.assertIn(name,str(error.exception))

    def test_model_contract_and_error(self):
        graph=Mock()
        graph.inputs,graph.outputs=[1],[1]
        graph.input.return_value.partial_shape=ov.PartialShape([1,3,640,640])
        graph.input.return_value.get_names.return_value={"images_bgr_topleft"}
        graph.output.return_value.partial_shape=ov.PartialShape([1,8400,6])
        path=Path("test.onnx")
        with patch.object(lamp_demo.ov,"Core") as core:
            read=core.return_value.read_model
            read.return_value=graph
            self.assertIs(lamp_demo.read_detector(path),graph)
            graph.input.return_value.get_names.return_value={"images"}
            with self.assertRaises(ValueError):lamp_demo.read_detector(path)
            graph.input.return_value.get_names.return_value={"images_bgr_topleft"}
            graph.output.return_value.partial_shape=ov.PartialShape([1,8400,85])
            with self.assertRaises(ValueError):lamp_demo.read_detector(path)
            read.side_effect=RuntimeError("invalid ONNX")
            with self.assertRaisesRegex(ValueError,"test.onnx"):lamp_demo.read_detector(path)

    def test_lamp_entry_uses_one_graph_for_preview_and_judge(self):
        app=field_station.App.__new__(field_station.App)
        app.ui=Mock()
        app.live=lamp_demo.LampLive.__new__(lamp_demo.LampLive)
        with patch.object(field_station, "LAMP_ONLY", True), \
             patch.object(lamp_demo, "detector_file", return_value=Path("new.onnx")), \
             patch.object(lamp_demo, "read_detector") as read, \
             patch.object(lamp_demo, "Model", side_effect=[Mock(),Mock()]) as model:
            app.load()
            read.assert_called_once_with(Path("new.onnx"))
            self.assertEqual([c.args for c in model.call_args_list],[("top",read.return_value)]*2)
            self.assertIsNot(app.models["top"],app.live.models["top"])
            self.assertNotIn("side",app.models)


if __name__ == "__main__":
    unittest.main()
