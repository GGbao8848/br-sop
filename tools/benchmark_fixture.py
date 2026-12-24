"""Offline stress test. Overlays are fixed in image space across every pulse.
Only aggregate counts and timings go to stdout. No camera access or frame exports.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
from lamp_demo import LampLive, decide
from top_scene import Scene


class Probe:
    def __init__(self, loc):
        self.loc = loc

    def locate(self, frame):
        start = perf_counter()
        self.result = self.loc.locate(frame)
        self.ms = (perf_counter()-start)*1000
        return self.result


class Fixture:
    def __init__(self, name, center, angle, width, move=False):
        self.name, self.move = name, move
        self.transform = cv.getRotationMatrix2D((960, 540), 4, .96)
        self.transform[:, 2] += (45, 20)
        y, x = np.ogrid[:1080, :1920]
        a = np.deg2rad(angle)
        d = (y-center[1])*np.cos(a) - (x-center[0])*np.sin(a)
        self.cover = np.abs(d) < width/2
        hull = cv.convexHull(cv.findNonZero(self.cover.astype(np.uint8)))
        self.polygon = cv.approxPolyDP(hull, 2, True).reshape(-1,2).tolist()
        # Soft offset shadow, brushed metal, specular stripe and dark bevel.
        shadow = (np.abs(d-18) < width/2).astype(np.float32)
        self.alpha = 1-.36*cv.GaussianBlur(shadow,(41,41),9)
        t = d[self.cover]/width
        level = 130+57*t+103*np.exp(-((t+.18)/.10)**2)
        level += np.random.default_rng(123).normal(0,5,t.shape)
        level[np.abs(t)>.46] = 54
        self.metal = np.clip(level[:,None]+[8,3,0],0,255).astype(np.uint8)

    def apply(self, frame):
        if self.move:
            frame = cv.warpAffine(frame,self.transform,(1920,1080))
        result = cv.multiply(frame, cv.merge([self.alpha]*3), dtype=cv.CV_8U)
        result[self.cover] = self.metal
        return result


def benchmark(recording, reference, masked_only=False):
    events = [e for p in sorted(reference.glob("piece-*/summary.json"))
              for e in json.loads(p.read_text(encoding="utf8"))["events"]
              if e.get("state") in ("hit","repeat")]
    cap = cv.VideoCapture(str(recording/"top.mp4"), cv.CAP_FFMPEG,
                          [cv.CAP_PROP_N_THREADS,2])
    if not events or not cap.isOpened() or abs(cap.get(cv.CAP_PROP_FPS)-25)>.01:
        raise ValueError("Expected 25 fps top.mp4 and paired reference hits")
    samples = []
    try:
        for event in events:
            if event["top"]<3 or not cap.set(cv.CAP_PROP_POS_FRAMES,event["top"]-3):
                raise ValueError("Missing pre-roll")
            frames = [None]*9
            for i in range(1,8):
                ok, f = cap.read()
                if not ok or f.shape[:2] != (1080,1920):
                    raise ValueError("Missing 1080p frame")
                if i in (1,4,7):
                    frames[i] = f
            samples.append((event["joint"],frames))
    finally:
        cap.release()
    model = LampLive().prepare_models()
    model.loc = probe = Probe(model.loc)
    decide(model, samples[0][1], {})
    points = []
    for joint, frames in samples:
        event = {}
        decide(model,frames,event)
        if event.get("joint") != joint:
            raise ValueError("Original replay mismatch")
        points.append(probe.result["points"])
    anchors = np.median(points,axis=0)
    print("original",len(samples),Counter(j for j,_ in samples),flush=True)
    scenarios = [
        ("edge", (960,780), 0, 60),
        ("horizontal", anchors[4], 0, 70),
        ("vertical_P01", anchors[0], 90, 90),
        ("vertical_P11", anchors[10], 90, 90),
        ("diagonal", anchors[5], 27, 80),
        ("plate", anchors[6], 90, 320),
        ("moved_diagonal", anchors[5], 27, 80, True),
        ("moved_plate", anchors[6], 90, 320, True),
    ]
    for spec in scenarios:
        fixture = Fixture(*spec)
        scene = Scene([fixture.polygon])
        stats = [Counter(),Counter()]
        times = [[],[]]
        misses = [Counter(),Counter()]
        for index,(joint,frames) in enumerate(samples):
            sample = frames.copy()
            for i in (1,4,7):
                sample[i] = fixture.apply(frames[i])
            xy = np.array(points[index][int(joint[1:])-1])
            if fixture.move:
                xy = fixture.transform @ np.r_[xy,1.]
            hidden = bool(fixture.cover[tuple(np.rint(xy[::-1]).astype(int))])
            for k in ((1,) if masked_only else (index%2,1-index%2)):
                for solver in (probe.loc.fast,probe.loc.full):
                    solver.feature_mask = scene.masks[solver.width] if k else None
                event = {}
                start = perf_counter()
                decide(model,sample,event,scene if k else None)
                times[k].append([probe.ms,(perf_counter()-start)*1000])
                counts = stats[k]
                counts["pose"] += int(probe.result is not None)
                counts["hidden"] += int(hidden)
                if event.get("blocked_point"):
                    counts["protected"] += 1
                    if event["blocked_point"] != joint:
                        counts["protected_wrong"] += 1
                if event.get("joint")==joint:
                    counts["same"] += 1
                    counts["hidden_same"] += int(hidden)
                elif event.get("state")=="hit":
                    counts["wrong"] += 1
                    print("WRONG",fixture.name,k,index,joint,event["joint"],flush=True)
                else:
                    counts["miss"] += 1
                    misses[k][joint] += 1
        for k in ([1] if masked_only else range(2)):
            print(fixture.name, "protected" if k else "baseline",dict(stats[k]),np.percentile(times[k],[50,95],axis=0).round(1).tolist(),
                  dict(misses[k]),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording",type=Path)
    parser.add_argument("reference",type=Path)
    parser.add_argument("--masked-only",action="store_true")
    args = parser.parse_args()
    benchmark(args.recording,args.reference,args.masked_only)
