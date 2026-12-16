"""All-pairs frame selection for the two fixed workstation cameras. No labels required."""
import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np

from prepare_sop_1214 import DEFAULT_OUT, write_csv

# Gray 0..255; coarse all-image gate, then the work area and its most changed patch.
LIMITS = dict(full=16.0, mean=7.5, changed=0.08, patch=55, detail=86, yellow=0.28)
PRIORITY = {"test": 0, "val": 1, "train": 2}


def describe(path, view):
    content = path.read_bytes()
    frame = cv.imdecode(np.frombuffer(content, np.uint8), cv.IMREAD_REDUCED_COLOR_2)
    if frame is None or frame.shape != (540, 960, 3):
        raise ValueError(path)
    thumb = cv.resize(frame, (320, 180), interpolation=cv.INTER_AREA)
    gray = cv.cvtColor(thumb, cv.COLOR_BGR2GRAY)
    # Mask changing timestamp and channel overlay. Never modify the training image.
    gray[8:17, :109] = 0
    gray[159:167, 230:266] = 0
    roi = np.s_[2:178, 70:268] if view == "side" else np.s_[20:153, :305]
    zone = gray[roi].copy()
    hsv = cv.cvtColor(thumb[roi], cv.COLOR_BGR2HSV)
    # High-chroma yellow on the grip. A guard against merging a small moved tool.
    yellow = cv.inRange(hsv, (12, 148, 150), (35, 255, 255))
    sharp = cv.Laplacian(zone, cv.CV_32F).var()
    dilated = cv.dilate(yellow, np.ones((7, 7), np.uint8))
    return hashlib.sha256(content).hexdigest(), gray, zone, yellow, float(sharp), dilated


def compare(a, b):
    if a[0] == b[0]:
        return dict(kind="sha256", **{key: 0 for key in LIMITS})
    full = cv.norm(a[1], b[1], cv.NORM_L1) / a[1].size
    if full > LIMITS["full"]:
        return None
    d = cv.absdiff(a[2], b[2])
    mean = cv.mean(d)[0]
    if mean > LIMITS["mean"]:
        return None
    changed = cv.countNonZero(cv.threshold(d, 23, 255, cv.THRESH_BINARY)[1]) / d.size
    if changed > LIMITS["changed"]:
        return None
    patch = cv.minMaxLoc(cv.blur(d, (14, 14)))[1]
    if patch > LIMITS["patch"]:
        return None
    detail = cv.minMaxLoc(cv.blur(d, (7, 7)))[1]
    if detail > LIMITS["detail"]:
        return None
    shift = cv.max(cv.subtract(a[3], b[5]), cv.subtract(b[3], a[5]))
    if shift.shape[1] == 198:  # Side view, avoid the vest at the operator's edge.
        shift = shift[:, :164]
    yellow = cv.minMaxLoc(cv.blur(shift, (6, 6)))[1] / 255
    if yellow > LIMITS["yellow"]:
        return None
    return dict(kind="visual", full=round(full, 4), mean=round(mean, 4),
                changed=round(changed, 5), patch=int(patch), detail=int(detail),
                yellow=round(yellow, 4))


def select(src, dest):
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"Refusing to replace an existing queue: {dest}")
    with (src / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len({r["file"] for r in rows}) != len(rows):
        raise ValueError("Repeated path in manifest")
    features = [describe(src / r["file"], r["view"]) for r in rows]
    # All pairs, including across val/train/test. Greedy suppression only against
    # retained exemplars; never drop a whole chain A~B~C when A differs from C.
    edges = [{} for _ in rows]
    pairs = 0
    for i, a in enumerate(features):
        for j in range(i):
            if rows[i]["view"] != rows[j]["view"] and features[j][0] != a[0]:
                continue
            pairs += 1
            result = compare(a, features[j])
            if result:
                edges[i][j] = edges[j][i] = result
    order = sorted(range(len(rows)), key=lambda i: (
        PRIORITY[rows[i]["split"]], -features[i][4], rows[i]["file"]))
    kept = set()
    dropped = []
    for i in order:
        matches = edges[i].keys() & kept
        if not matches:
            kept.add(i)
            continue
        j = min(matches, key=lambda j: (edges[i][j]["patch"], edges[i][j]["mean"], j))
        dropped.append(dict(removed=rows[i]["file"], kept=rows[j]["file"],
                            **edges[i][j]))
    remaining = sum(len(edges[i].keys() & kept) for i in kept) // 2
    if remaining or len({features[i][0] for i in kept}) != len(kept):
        raise RuntimeError("Deduplication verification failed")
    output = [dict(rows[i], sha256=features[i][0]) for i in sorted(kept)]
    for r in output:
        target = dest / r["file"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / r["file"], target)
    for view in {r["view"] for r in output}:
        (dest / view / "classes.txt").write_text("tool\n", encoding="utf-8")
    write_csv(dest / "manifest.csv", output)
    if dropped:
        write_csv(dest / "duplicates.csv", dropped)
    def counts(data):
        return dict(sorted(Counter(r["view"] + "/" + r["split"] for r in data).items()))
    summary = dict(opencv=cv.__version__, thresholds=LIMITS, before=counts(rows),
                   after=counts(output), removed=len(dropped), pairs_compared=pairs,
                   near_pairs_remaining=remaining, cross_split_matches_before=sum(
                       rows[i]["split"] != rows[j]["split"]
                       for i, neighbors in enumerate(edges) for j in neighbors if i > j))
    (dest / "stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=DEFAULT_OUT / "_candidates")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT / "queue")
    args = parser.parse_args()
    cv.setNumThreads(2)
    select(args.src, args.out)
