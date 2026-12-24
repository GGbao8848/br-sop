"""Run the real Tk replay path with both recorders enabled. Local, unpaced."""
import argparse
import json
import statistics
from pathlib import Path
from time import perf_counter, sleep
from unittest.mock import patch

import field_station as station
import live_sop
from field_events import Session
from live_sop import Live


def benchmark(src, *, pace_writes=False, point_order=None, unordered=False, realtime=False, scene=None):
    frames, starts, displays, actions, writes = {}, {}, [], [], []
    replay, process, log = station.replay_frames, Live.process, Session.log
    start = None

    def record(folder):
        nonlocal start
        start = perf_counter()
        writers = {}
        try:
            for view in station.VIEWS:
                writers[view] = station.Recorder(app.out, app.start_time, view)
            for view, image, sec, pts, index in replay(folder):
                if realtime:
                    sleep(max(0.,start+sec-perf_counter()))
                before = frames[view, index] = perf_counter()
                # Offline only. Include encoder backpressure in elapsed time.
                writer = writers[view]
                while pace_writes and writer.pending.qsize()>16 and not writer.failure:
                    sleep(.004)
                writers[view].write(image, app.start_time + sec, pts)
                writes.append((perf_counter() - before)*1000)
                yield view, image, sec, pts, index
        finally:
            for writer in writers.values():
                writer.close()

    def timed(self, piece, at, *args):
        starts[piece.number, round(at*1000)] = perf_counter()
        return process(self, piece, at, *args)

    def trace(self, kind, at, **kw):
        now = perf_counter()
        if kind == "action":
            key = kw["number"], round(at*1000)
            actions.append((key[0], kw["point"], kw["state"], starts[key], now))
        elif kind == "display":
            displays.append((kw["number"], kw["green"], now))
        return log(self, kind, at, **kw)

    with patch.object(station, "replay_frames", record), patch.object(Live, "process", timed), \
            patch.object(Session, "log", trace):
        root = station.tk.Tk()
        root.attributes("-alpha", 0)
        app = station.App(root, src, True, point_order, unordered)
        if scene is not None:
            if not scene.is_file():raise ValueError("Missing scene profile")
            app.scene_path=scene
        root.mainloop()
    if app.connection_error:raise RuntimeError(app.connection_error)
    if not writes or app.live.warning:
        raise RuntimeError(app.live.warning or "No recording samples")
    elapsed = perf_counter()-start
    events = []
    for path in sorted(app.out.glob("piece-*/summary.json")):
        events.extend(json.loads(path.read_text(encoding="utf8"))["events"])
    if len(events) != len(actions):
        raise RuntimeError("Decision and archive counts differ")
    feedback, total, decision, render = [], [], [], []
    for (number, point, state, began, logged), event in zip(actions, events):
        frame = frames.get(("side", event["side"]))
        if frame is not None:
            decision.append(1000*(logged-frame))
        if state != "hit":
            continue
        shown = next(t for n, green, t in displays if n == number and point in green and t >= logged)
        render.append(1000*(shown-logged))
        feedback.append(1000*(shown-began))
        total.append(1000*(shown-frames["side",event["side"]]))
    metrics = dict(elapsed_s=elapsed, frames=len(writes), actions=len(actions),
                   mode="lamp-demo" if station.LAMP_ONLY else "demo" if live_sop.DEMO else "production",
                   pace_writes=pace_writes, realtime=realtime, unordered=unordered,
                   frame_to_decision_ms=decision, log_to_tile_ms=render,
                   write_call_ms=statistics.median(writes), write_total_ms=sum(writes),
                   judge_to_tile_ms=feedback, frame_to_tile_ms=total)
    (app.out/"benchmark.json").write_text(json.dumps(metrics,indent=2),encoding="utf8")
    return app.out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording",type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true")
    mode.add_argument("--lamp-demo", action="store_true")
    parser.add_argument("--pace-writes", action="store_true", help="Wait if accelerated replay outruns encoders")
    order = parser.add_mutually_exclusive_group()
    order.add_argument("--unordered", action="store_true", help="Unordered lamp detection")
    parser.add_argument("--scene",type=Path,help="Use a local lamp-demo top scene for replay only")
    parser.add_argument("--realtime", action="store_true", help="Pace input by source clocks; decode stalls can still delay replay")
    order.add_argument("--point-order", help="Comma-separated target order for --lamp-demo")
    args = parser.parse_args()
    if (args.point_order is not None or args.unordered) and not args.lamp_demo:
        parser.error("Point mode requires --lamp-demo")
    station.LAMP_ONLY = args.lamp_demo
    live_sop.DEMO = args.demo or args.lamp_demo
    print(benchmark(args.recording.resolve(), pace_writes=args.pace_writes, point_order=args.point_order,
                    unordered=args.unordered, realtime=args.realtime, scene=args.scene))
