"""Run the real Tk replay path with both recorders enabled. Local, unpaced."""
import argparse
import json
import statistics
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import field_station as station
from field_events import Session
from live_sop import Live


def benchmark(src):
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
                before = frames[view, index] = perf_counter()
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
        app = station.App(root, src, True)
        root.mainloop()
    if not writes or app.live.warning:
        raise RuntimeError(app.live.warning or "No recording samples")
    elapsed = perf_counter()-start
    events = []
    for path in sorted(app.out.glob("piece-*/summary.json")):
        events.extend(json.loads(path.read_text(encoding="utf8"))["events"])
    if len(events) != len(actions):
        raise RuntimeError("Decision and archive counts differ")
    feedback, total = [], []
    for (number, point, state, began, logged), event in zip(actions, events):
        if state != "hit":
            continue
        shown = next(t for n, green, t in displays if n == number and point in green and t >= logged)
        feedback.append(1000*(shown-began))
        total.append(1000*(shown-frames["side",event["side"]]))
    metrics = dict(elapsed_s=elapsed, frames=len(writes), actions=len(actions),
                   write_call_ms=statistics.median(writes), write_total_ms=sum(writes),
                   judge_to_tile_ms=feedback, frame_to_tile_ms=total)
    (app.out/"benchmark.json").write_text(json.dumps(metrics,indent=2),encoding="utf8")
    return app.out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording",type=Path)
    print(benchmark(parser.parse_args().recording.resolve()))
