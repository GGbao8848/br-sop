"""These rules are testable without camera, GUI, model, or archive imports."""
import unittest

from point_rules import decide_point, next_target


class PointRulesTests(unittest.TestCase):
    def test_out_of_order_is_not_credited_when_its_turn_arrives(self):
        order = ("P02", "P01")
        accepted = set()
        good, changes, info = decide_point(order, accepted, "P01", "hit")
        self.assertEqual(good, set())
        self.assertEqual(changes, {
            "state": "out_of_order", "reason": "跳号：应测 P02，实测 P01，未计入",
        })
        self.assertEqual(info, {"expected": "P02", "next_expected": "P02"})
        good, changes, info = decide_point(order, accepted, "P02", "hit")
        self.assertEqual(accepted, set())
        self.assertEqual(good, {"P02"})
        self.assertEqual(changes, {})
        self.assertEqual(info, {"expected": "P02", "next_expected": "P01"})
        self.assertIsNone(next_target(order, {"P01", "P02"}))

    def test_non_hits_invalid_codes_and_duplicates_do_not_move_order(self):
        order = ("P01", "P02")
        accepted = {"P01"}
        for key, state, change in [
            ("P02", "unknown", {}), ("N01", "other", {}),
            ("N01", "hit", {"state": "unknown", "reason": "非有效目标编号，需复核"}),
            ("P01", "hit", {"state": "repeat"}),
        ]:
            with self.subTest(key=key, state=state):
                self.assertEqual(decide_point(order, accepted, key, state), (
                    {"P01"}, change, {"expected": "P02", "next_expected": "P02"},
                ))

    def test_legacy_mode_has_no_order_metadata(self):
        self.assertIsNone(next_target(None, set()))
        self.assertEqual(decide_point(None, set(), "P02", "hit"), ({"P02"}, {}, {}))
        self.assertEqual(decide_point(None, {"P02"}, "P02", "hit"),
                         ({"P02"}, {"state": "repeat"}, {}))
