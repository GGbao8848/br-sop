"""Local 1080p/25 fps top-event benchmark. No images or coordinates are exported."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from lamp_demo import LampLive, decide, register


def cases(frames, event):
    yield "original", frames
    matrix = cv.getRotationMatrix2D((960, 540), 4, .96)
    matrix[:, 2] += [45, 20]
    moved, covered, hidden = frames.copy(), frames.copy(), frames.copy()
    x, y, w, h = map(int, event["toprect"])
    for index in (1, 4, 7):
        moved[index] = cv.warpAffine(frames[index], matrix, (1920, 1080))
        covered[index] = moved[index].copy()
        covered[index][150:750, 650:1270] = 100
        hidden[index] = frames[index].copy()
        hidden[index][max(0, y-20):y+h+20, max(0, x-20):x+w+20] = 100
    yield "moved", moved
    yield "moved_with_cover", covered
    yield "tool_hidden", hidden


def benchmark(recording, reference):
    events = [event for path in sorted(reference.glob("piece-*/summary.json"))
              for event in json.loads(path.read_text(encoding="utf8"))["events"]
              if event.get("state") in ("hit", "repeat")]
    if not events:
        raise ValueError("Expected a lamp replay with hits for this recording")
    model = LampLive().prepare_models()
    cap = cv.VideoCapture(str(recording / "top.mp4"), cv.CAP_FFMPEG,
                          [cv.CAP_PROP_N_THREADS, 2])
    counts, timings = {}, []
    try:
        if not cap.isOpened() or abs(cap.get(cv.CAP_PROP_FPS)-25) > .01:
            raise ValueError("Expected a 25 fps top.mp4")
        for event in events:
            start = event["top"] - 3
            if start < 0 or not cap.set(cv.CAP_PROP_POS_FRAMES, start):
                raise ValueError("Missing pre-roll")
            frames = [None] + [cap.read()[1] for _ in range(7)] + [None]
            if any(f is None or f.shape[:2] != (1080, 1920) for f in frames[1:8]):
                raise ValueError("Expected seven intact 1080p frames")
            if not timings:
                decide(model, frames, {})
            for name, sample in cases(frames, event):
                stats = counts.setdefault(name, Counter())
                t0 = perf_counter()
                points, _ = register(model.loc, "top", sample[4])
                t1 = perf_counter()
                if name == "original":
                    model.predict(sample[4])
                result = {}
                t2 = perf_counter()
                decide(model, sample, result)
                t3 = perf_counter()
                if name == "original":
                    timings.append([t1-t0, t2-t1, t3-t2])
                stats["registered"] += int(points is not None)
                stats["total"] += 1
                key = result.get("joint")
                if key is None:
                    stats["unconfirmed"] += 1
                elif name == "tool_hidden" or key != event["joint"]:
                    stats["unexpected"] += 1
                else:
                    stats["matched"] += 1
    finally:
        cap.release()
    for name, stats in counts.items():
        print(name, dict(stats))
    print("Original ms (P50/P95): registration, one prediction, full decision")
    print(np.percentile(np.asarray(timings)*1000, [50, 95], axis=0).round(2))
    return any(s["unexpected"] for s in counts.values()) or counts["original"]["unconfirmed"] > 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("reference", type=Path, help="Previous replay of the same recording")
    args = parser.parse_args()
    raise SystemExit(int(benchmark(args.recording, args.reference)))
