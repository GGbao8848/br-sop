"""Inject a missing interval into a local two-camera replay; never connect to cameras."""
import argparse
import json
from pathlib import Path

from field_events import Session
from field_review import folder, register
from field_station import replay_frames
from lamp_demo import LampLive
from top_scene import Scene


def benchmark(recording, scene_path, loss, recovery, check, end):
    if not (0 < loss < recovery < check < end):
        raise ValueError("Invalid outage times")
    scene = Scene.load(scene_path)
    if not scene:
        raise ValueError("Learn an empty view before replay")
    live = LampLive()
    live.point_order = None
    model = live.prepare_models()
    live.configure_scene(scene)
    out = folder("interruption-test")
    live.start(Session(out, 0., "离线断流试验"))
    previous = None
    verified = False
    try:
        for view, image, t, pts, i in replay_frames(recording):
            if t >= end:
                break
            if t >= loss and previous is None:
                live.tasks.join()
                previous = live.piece
                old = live.checked.copy()
                if not previous or not old or live.change.hold:
                    raise ValueError("Choose an active round with confirmed points before the outage")
                live.fault("top", loss, "测试注入断流，轮次存疑")
            if loss <= t < recovery:
                continue
            live.feed(view, image, t, pts, i)
            if view == "top" and i % 12 == 0 and (live.change.waiting or live.change.hold):
                points, _ = register(model.loc, "top", image)
                live.observe(view, t, image, None, points, True)
            if previous is not None and not verified and t >= check:
                live.tasks.join()
                if live.piece is not previous or not live.change.hold or live.checked != old:
                    raise RuntimeError("Missing identity hold or stale credit")
                print("Frozen", previous.number, sorted(old))
                verified = True
            if verified and live.piece and live.piece is not previous:
                if live.checked or live.number != previous.number+1:
                    raise RuntimeError("Incorrect restart")
                print("Fresh", live.number, sorted(live.checked))
                break
        else:
            raise ValueError("Recording ended early")
        if not verified or not live.piece or live.piece is previous:
            raise ValueError("Expected an empty interval and fresh part after the check")
    finally:
        if not live.stop().wait(60):
            raise TimeoutError("Archive did not drain")
    summary = json.loads((previous.out/"summary.json").read_text(encoding="utf8"))
    if set(summary["checked"]) != old or not summary["needs_review"]:
        raise RuntimeError("Lost archive or missing review flag")
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--times", nargs=4, type=float, required=True,
                        metavar=("LOSS", "RECOVERY", "CHECK", "END"),
                        help="Replay seconds. Hide a change, check hold, then allow another change.")
    args = parser.parse_args()
    benchmark(args.recording, args.scene, *args.times)
