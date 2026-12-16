"""Offline overhead registration prototype. Output is geometry only, never a PASS."""
from local_1214 import load_local
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

# Workpiece polygons at 960x540; do not learn the table, operator or timestamp.
MASKS = load_local("MASKS")


def project(points, matrix):
    return cv.perspectiveTransform(np.float32(points).reshape(-1, 1, 2), matrix)[:, 0]


def gray(frame):
    if frame is None or frame.shape[1] * 9 != frame.shape[0] * 16:
        raise ValueError("Expected an uncropped 16:9 frame")
    return cv.resize(cv.cvtColor(frame, cv.COLOR_BGR2GRAY), (1440, 810), interpolation=cv.INTER_AREA)


class Locator:
    def __init__(self, folder, config=None):
        self.sift = cv.SIFT_create(nfeatures=3200, contrastThreshold=0.024)
        self.bf = cv.BFMatcher()
        self.refs = {}
        cfg = json.loads((config or folder / "studs.json").read_text(encoding="utf-8"))
        for name, poly in MASKS.items():
            ref = gray(cv.imread(str(folder / (name + ".jpg"))))
            mask = cv.fillPoly(np.zeros_like(ref), [np.int32(np.array(poly) * 1.5)], 255)
            key, desc = self.sift.detectAndCompute(ref, mask)
            self.refs[name] = (cfg[name], key, desc)

    def locate(self, frame):
        image = gray(frame)
        key, desc = self.sift.detectAndCompute(image, None)
        options = []
        if desc is None or len(desc) < 2:
            return None
        for name, (config, ref_key, ref_desc) in self.refs.items():
            matches = [m for m, n in self.bf.knnMatch(ref_desc, desc, k=2)
                       if m.distance < 0.72 * n.distance]
            if len(matches) < 24:
                continue
            a = np.float32([ref_key[m.queryIdx].pt for m in matches])
            b = np.float32([key[m.trainIdx].pt for m in matches])
            H, inliers = cv.findHomography(a, b, cv.RANSAC, 3.5)
            if H is None or inliers.sum() < 24 or inliers.mean() < 0.45:
                continue
            use = inliers.ravel().astype(bool)
            err = np.linalg.norm(project(a[use], H) - b[use], axis=1)
            coverage = cv.contourArea(cv.convexHull(a[use])) / image.size
            # Reject the other template matching through a 180 degree rotation.
            p, q, r = project([[720, 405], [820, 405], [720, 505]], H)
            if not (55 < (q-p)[0] < 140 and 55 < (r-p)[1] < 140
                    and abs((q-p)[1]) < 42 and abs((r-p)[0]) < 42
                    and coverage > 0.10 and np.median(err) < 2):
                continue
            def mapped(field):
                raw = np.float32(config[field]) * (1440 / 3840)
                return project(raw, H) * (frame.shape[1] / 1440)
            xy = mapped("tip_centers_4k")
            if (xy < 0).any() or (xy >= frame.shape[1::-1]).any():
                continue
            options.append(dict(template=name, inliers=int(use.sum()),
                                median_inlier_px=round(float(np.median(err) * frame.shape[1] / 1440), 2),
                                points=xy.tolist(), exclude=mapped("nearby_exclusions_4k").tolist()))
        options.sort(key=lambda result: -result["inliers"])
        if not options or (len(options) > 1 and options[0]["inliers"] < 1.5 * options[1]["inliers"]):
            return None
        return options[0]


def assign(result, tip, width):
    """Input is a separately measured tool tip in this frame. Conservative draft gates."""
    if not result or tip is None or not np.isfinite(tip).all():
        return "unknown"
    centers = np.array(result["points"] + result["exclude"])
    dist = np.linalg.norm(centers - tip, axis=1) * 1920 / width
    first, second = np.argsort(dist)[:2]
    if dist[first] > 14 or dist[second] - dist[first] < 10:
        return "unknown"
    return f"P{first + 1:02}" if first < 11 else "other"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--tip", nargs=2, type=float)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--folder", type=Path, default=Path(__file__).resolve().parents[1]
                        / "datasets/sop_1214/calibration")
    args = parser.parse_args()
    frame = cv.imread(str(args.image))
    result = Locator(args.folder, args.config).locate(frame)
    print(json.dumps(dict(registration=result, candidate=assign(result, args.tip, frame.shape[1]))))
