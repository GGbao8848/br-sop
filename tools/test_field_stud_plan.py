"""Station UI regressions without opening a camera or desktop display."""
from pathlib import Path
import queue
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np
from types import SimpleNamespace

import field_station as station
from field_events import Piece

TARGETS = ("P01", "P02", "P03")


class PlanHarness(station.StudPlan):
    """Capture drawing calls on the real canvas draw path, with controllable geometry."""
    def __init__(self):
        self.source = np.zeros((240, 360, 3), np.uint8)
        self.positions = dict(zip(TARGETS,[(.2,.3),(.5,.6),(.8,.3)]))
        self.size = self.good = self.expected = None
        self.requested = (frozenset(),None)
        self.dimensions = (1,1)
        self.visible = False
        self.create_image = Mock()
        self.create_oval = Mock()
        self.create_rectangle = Mock()
        self.create_line = Mock()
        self.create_text = Mock()
        self.delete = Mock()

    def place(self, **kwargs):
        self.visible = True

    def place_forget(self):
        self.visible = False

    def winfo_ismapped(self):
        return self.visible

    def winfo_width(self):
        return self.dimensions[0]

    def winfo_height(self):
        return self.dimensions[1]

    def centers(self):
        found = {}
        for call in self.create_oval.call_args_list:
            outline = call.kwargs["outline"]
            if outline not in ("#091925",station.CURRENT_BLUE):continue
            x0,_,x1,_ = call.args
            x = (x0+x1)/2
            code=min(self.positions,key=lambda k: abs(self.winfo_width()/2
                +(self.positions[k][0]-.5)*self.w-x))
            found.setdefault(code,{})[outline] = call
        return found


class StationPlanTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(station.tk,"PhotoImage",return_value="static image"))
        self.app = app = station.App.__new__(station.App)
        app.plan=PlanHarness()
        app.show_side=Mock()
        app.show_side.get.return_value=False
        app.left_heading=Mock()
        app.live=Mock()
        app.live.lock=threading.Lock()
        app.live.change.waiting=app.live.change.hold=False
        app.live.checked=set()
        app.live.gap_count=app.live.pulse_until=0
        app.live.warning=app.live.note=""
        app.live.feedback=queue.SimpleQueue()
        app.session=None
        app.mode="生产中"
        app.updated={}
        app.cams={}
        app.images={v:Mock() for v in station.VIEWS}
        app.status={v:Mock() for v in station.VIEWS}
        app.photos={}
        app.stop=Mock()
        app.finishing=None
        app.total=Mock()
        app.outcome=Mock()
        app.tiles=[]
        self.piece = Piece.__new__(Piece)
        self.piece.point_order = TARGETS
        self.piece.checked = set()
        self.piece.order_errors = 0
        app.live.piece = self.piece
        self.app.switch_left()
        app.plan.dimensions=(640,420)
        self.addCleanup(app.plan.create_oval.reset_mock)

    def markers(self):
        self.app.plan.create_oval.reset_mock()
        self.app.show_points()
        return self.app.plan.centers()

    def expect(self, markers, point, checked=()):
        self.assertEqual(set(markers),set(TARGETS))
        for code, paints in markers.items():
            main=paints["#091925"]
            self.assertEqual(main.kwargs["fill"],"#158353" if code in checked else "#ffda67")
            ring=paints.get(station.CURRENT_BLUE)
            self.assertEqual(ring is not None,code==point)
            if ring is not None:
                self.assertNotIn("fill",ring.kwargs)
                self.assertGreaterEqual(ring.kwargs["width"],4)
                self.assertGreater(ring.args[2]-ring.args[0], main.args[2]-main.args[0]+8)

    def action(self, code, state="hit"):
        event=dict(geometry=code, state=state)
        self.app.live.checked, _ = self.piece.check_action(event)
        self.piece.checked=self.app.live.checked.copy()
        return event["state"]

    def test_initial_draw_waits_for_dimensions_and_recovers_on_map(self):
        plan=self.app.plan
        plan.dimensions=(1,1)
        self.app.show_points()
        plan.create_image.assert_not_called()
        self.assertEqual(plan.requested,(frozenset(),"P01"))
        plan.dimensions=(640,420)
        plan.repaint()  # the Configure/Map handler below receives the new bounds
        self.expect(plan.centers(),"P01")
        plan.create_image.assert_called_once()
        self.app.show_points()
        plan.create_image.assert_called_once()

    def test_confirmed_wrong_repeat_complete_and_changeover_marker_behavior(self):
        self.expect(self.markers(),"P01")
        unchanged = self.app.plan.requested
        self.assertEqual(self.action("P02"),"out_of_order")
        self.assertFalse(self.markers())  # no repaint, same state
        self.assertEqual(self.app.plan.requested,unchanged)
        self.assertEqual(self.action("P01"),"hit")
        self.expect(self.markers(),"P02",("P01",))
        unchanged = self.app.plan.requested
        self.assertEqual(self.action("P01"),"repeat")
        self.assertFalse(self.markers())
        self.assertEqual(self.app.plan.requested,unchanged)
        self.action("P02")
        self.expect(self.markers(),"P03",("P01","P02"))
        self.action("P03")
        self.expect(self.markers(),None,TARGETS)
        self.app.live.change.waiting=True
        self.app.live.piece=None
        self.app.live.checked=set()
        self.expect(self.markers(),None)
        self.app.live.change.waiting=False
        self.app.live.piece=self.piece
        self.expect(self.markers(),"P01")

    def test_reopening_point_plan_fits_entire_image_at_current_size(self):
        plan=self.app.plan
        self.expect(self.markers(),"P01")
        self.app.show_side.get.return_value=True
        self.app.switch_left()
        self.assertFalse(plan.visible)
        self.assertIsNone(plan.size)
        # Resize while the other view is up; do not keep the old bounds.
        for width,height in [(250,610),(880,155)]:
            self.app.show_side.get.return_value=True
            self.app.switch_left()
            plan.dimensions=(width,height)
            self.app.show_side.get.return_value=False
            self.app.switch_left()
            self.assertEqual(plan.size,(width,height))
            self.assertLessEqual(plan.w,width-48)
            self.assertLessEqual(plan.h,height-48)
            self.assertLessEqual(abs(plan.w/plan.h-1.5),1/plan.h)
            self.assertEqual(plan.create_image.call_args.args,(width/2,height/2))
            centered=plan.centers()["P01"][station.CURRENT_BLUE]
            x0,y0,x1,y1=centered.args
            self.assertTrue(0<=x0<x1<width and 0<=y0<y1<height)
            self.assertEqual(plan.expected,"P01")

    def test_stop_both_panes_idle_and_real_start_restores_plan_without_prior_marks(self):
        app=self.app
        self.action("P01")
        self.expect(self.markers(),"P02",("P01",))
        app.show_side.get.return_value=True
        app.switch_left()
        self.assertFalse(app.plan.visible)
        app.live.stop.return_value=threading.Event()
        app.busy=lambda mode:setattr(app,"mode",mode)
        app.disconnect()
        for panel in app.images.values():
            panel.configure.assert_called_once_with(image="",text="等待开始")
        self.assertEqual(app.plan.requested,(frozenset(),None))
        app.show_side.get.return_value=False
        app.switch_left()
        self.assertFalse(app.plan.visible)  # unchecked switch does not reopen the plan while archiving
        self.assertIsNone(app.plan.size)
        app.mode="就绪"
        app.switch_left()
        app.show_points()
        self.assertFalse(app.plan.visible)  # both preview widgets still say 等待开始

        # Exercise the real Start handler with I/O fakes, not network or recorders.
        app.replay=None
        app.accept=False
        app.inputs={k:Mock() for k in ("side","top","channel","user","pwd")}
        for k,control in app.inputs.items():control.get.return_value=k
        app.remember=Mock()
        app.remember.get.return_value=False
        app.models={}
        app.ui=queue.Queue()
        app.msg=Mock()
        def fresh(session):
            app.live.checked=set()
            app.live.piece=None
        app.live.start.side_effect=fresh
        with (
            patch.object(station.shutil,"disk_usage",return_value=SimpleNamespace(free=3*1024**3)),
            patch.object(station,"endpoint",return_value="camera fixture"),
            patch.object(station,"folder",return_value=Path("shift-fixture")),
            patch.multiple(station,Camera=Mock(return_value=Mock(delay=0.)),Recorder=Mock(),Session=Mock()),
        ):
            app.start()
        self.assertEqual(app.mode,"生产中")
        self.assertTrue(app.plan.visible)
        self.assertEqual(app.plan.size,app.plan.dimensions)
        self.assertEqual(app.plan.requested,(frozenset(),None))
        app.plan.create_oval.reset_mock()
        app.live.piece=self.piece
        self.expect(self.markers(),"P01")

    def test_demo_window_title_drops_disclaimer_but_keeps_detection_mode(self):
        for demo,label in [(True,"演示"),(False,"生产检测")]:
            root=Mock()
            with (
                patch.multiple(station.App,setup=Mock(),busy=Mock(),thread=Mock(),tick=Mock()),
                patch.multiple(station.tk,StringVar=Mock(),BooleanVar=Mock()),
                patch.object(station.live_sop,"DEMO",demo),
                patch.object(station,"HOME",Mock()),
                patch.object(station,"Live",Mock()),
                patch.object(station.field_secret,"load",return_value=("","")),
            ):
                station.App(root)
            root.title.assert_called_once_with(f"BR-SOP   /   {label} · 双路留证")

if __name__=="__main__":
    unittest.main()
