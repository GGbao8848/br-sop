"""Measure a checkout's overhead paths on identical local frame windows."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import cv2 as cv
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="Checkout with local datasets and models")
    parser.add_argument("recording", type=Path)
    parser.add_argument("reference", type=Path, help="Reviewed piece folders")
    parser.add_argument("--positive", type=int, nargs="*", default=[])
    parser.add_argument("--negative", type=int, nargs="*", default=[])
    parser.add_argument("--profile", type=Path)
    args = parser.parse_args()
    if args.profile:
        os.environ["BRSOP_CAMERA_PROFILE"] = str(args.profile.resolve())
    else:
        os.environ.pop("BRSOP_CAMERA_PROFILE", None)
    sys.path.insert(0, str(args.checkout.resolve()/"tools"))
    from lamp_demo import LampLive, decide, register
    cv.setNumThreads(2)
    events = {}
    for path in sorted(args.reference.glob("piece-*/summary.json")):
        for event in json.loads(path.read_text(encoding="utf8"))["events"]:
            if event.get("joint"):
                events[event["top"]] = event["joint"]
    if not events:
        parser.error("Reference contains no point events")
    positives = set(events).union(args.positive)
    if positives.intersection(args.negative):
        parser.error("Overlapping labels")
    model = LampLive().prepare_models()
    cap = cv.VideoCapture(str(args.recording/"top.mp4"), cv.CAP_FFMPEG,
                          [cv.CAP_PROP_N_THREADS,2])
    times, decisions = [], []
    poses = false_poses = misses = wrong = 0
    for i in sorted(positives.union(args.negative)):
        if i < 0 or (i in events and i < 3):
            parser.error("Invalid frame window")
        start = i-3 if i in events else i
        if not cap.set(cv.CAP_PROP_POS_FRAMES, start):
            raise RuntimeError(f"Cannot seek to frame {start}")
        frames = [cap.read()[1] for _ in range(7 if i in events else 1)]
        if any(frame is None for frame in frames):
            raise RuntimeError(f"Incomplete window at frame {i}")
        t = time.perf_counter()
        points, _ = register(model.loc, "top", frames[len(frames)//2])
        elapsed = (time.perf_counter()-t)*1000
        if i in positives:
            times.append(elapsed)
            poses += int(points is not None)
        else:
            false_poses += int(points is not None)
        if i in events:
            result = {}
            t = time.perf_counter()
            decide(model, [None]+frames+[None], result)
            decisions.append((time.perf_counter()-t)*1000)
            point = result.get("joint")
            misses += int(not point)
            wrong += int(bool(point) and point != events[i])
    cap.release()
    print(json.dumps(dict(registered=poses, positives=len(positives),
                          false_poses=false_poses, negatives=len(set(args.negative)),
                          events=len(events), misses=misses, wrong=wrong,
                          pose_ms_p50_p95=np.percentile(times,[50,95]).round(1).tolist(),
                          decision_ms_p50_p95=np.percentile(decisions,[50,95]).round(1).tolist())))


if __name__ == "__main__":
    main()
