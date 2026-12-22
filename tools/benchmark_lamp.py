"""Local lamp-only benchmark on reviewed LED centres, never a torque verdict.

Run this script with each checkout's Python and the same recording and review.
Select a reviewed reference with one side LED marker per real flash.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from lamp_demo import LampLive, TopChange


def collector():
    # No model, worker threads or station connections. Keep queued pulse centres.
    obj = LampLive.__new__(LampLive)
    obj.change = TopChange()
    obj.piece = None
    obj.clear(0)
    return obj


def variants(seq, x, y):
    for name, scale, tx, ty, gain in [
        ("original", 1, x, y, 1), ("edge", 1, 140, 940, 1),
        ("near", 3, 900, 500, 1), ("far", .65, 900, 500, 1),
        ("dim", 1, x, y, .75), ("rotation", 1, 1760, 145, 1),
    ]:
        transform = cv.getRotationMatrix2D((x, y), 25 if name == "rotation" else 0, scale)
        transform[:, 2] += [tx-x, ty-y]
        frames = [cv.warpAffine(f, transform, (1920, 1080)) if scale != 1 or tx != x
                  else cv.convertScaleAbs(f, alpha=gain) for f in seq]
        yield name, frames, (tx, ty), scale, False
        for frame in frames:
            cv.circle(frame, (tx, ty), int(23*scale), (30, 30, 30), -1)
        yield name, frames, (tx, ty), scale, True


def evaluate(cap, review):
    events = [e for p in sorted(review.glob("piece-*/summary.json"))
              for e in json.loads(p.read_text(encoding="utf8"))["events"]]
    if not events or cap.get(3) != 1920 or cap.get(4) != 1080 or cap.get(5) != 25:
        raise ValueError("需要 1920×1080、25 fps 侧视录像及核对过的亮灯样本")
    live = collector()
    elapsed = 0.
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        start = perf_counter()
        live.read_lamp(frame, count*.04, count*.04)
        elapsed += perf_counter()-start
        count += 1
    if not count or count != int(cap.get(7)):
        raise ValueError("侧视录像不完整")
    live.queue_light()
    print("frames", count, "ms/frame", round(elapsed*1000/count, 3),
          "pulse centres", [round(v[0]*25) for v in live.pending])
    stats = {}
    for event in events:
        mark = event["sidemarks"][0]
        if mark[0] != "LED" or event["side"] < 6:
            raise ValueError("需要带 LED 中心和完整窗口的参考记录")
        cap.set(cv.CAP_PROP_POS_FRAMES, event["side"]-6)
        seq = [cap.read()[1] for _ in range(13)]
        if any(f is None for f in seq):
            raise ValueError("无法读取参考帧")
        for name, frames, target, scale, negative in variants(seq, *map(int, mark[1:3])):
            live = collector()
            start = perf_counter()
            for i, image in enumerate(frames):
                live.read_lamp(image, i*.04, i*.04)
            live.queue_light()
            ms = (perf_counter()-start)*1000
            found = any(np.linalg.norm(np.array(h[1][0])-target) < 25*scale for h in live.pending)
            row = stats.setdefault(name, [0, 0, 0.])
            row[0] += int(not negative and not found)
            row[1] += int(negative and bool(live.pending))
            row[2] += ms
    print("windows per class", len(events))
    print("variant  misses  negative_triggers  ms/frame")
    for name, (miss, false, ms) in stats.items():
        print(name, miss, false, round(ms/(26*len(events)), 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("review", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(2)
    capture = cv.VideoCapture(str(args.recording/"side.mp4"), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 2])
    try:
        evaluate(capture, args.review)
    finally:
        capture.release()
