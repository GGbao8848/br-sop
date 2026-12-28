"""Optional local camera calibration, fixed for the lifetime of the station."""
from functools import lru_cache
import os
from pathlib import Path

import cv2 as cv
import numpy as np


class CameraProfile:
    def __init__(self, path):
        self.refs = {}
        with np.load(path, allow_pickle=False) as data:
            self.short_diagonal = bool(data.get("short_diagonal", False))
            def points(key, count, w, h):
                a = np.asarray(data[key], dtype=np.float32)
                if a.shape != (count, 2) or not ((a >= 0) & (a < [w, h])).all():
                    raise ValueError(f"Invalid calibration: {key}")
                return a

            cfg = dict(tip_centers_4k=points("tips", 11, 3840, 2160),
                       nearby_exclusions_4k=points("other", 19, 3840, 2160))
            for width in (960, 1440):
                desc = np.asarray(data[f"desc{width}"], dtype=np.float32)
                if desc.ndim != 2 or desc.shape[1] != 128 or len(desc) < 24 or not np.isfinite(desc).all():
                    raise ValueError("Invalid SIFT descriptors")
                xy = points(f"xy{width}", len(desc), width, width*9//16)
                self.refs[width] = (cfg, [cv.KeyPoint(float(x), float(y), 1) for x,y in xy], desc)
            self.zones = tuple(tuple(map(int, row)) for row in data["zones"])
            for x,y,r,b in self.zones:
                if not (0 <= x < r <= 1920 and 0 <= y < b <= 1080):
                    raise ValueError("Invalid lamp exclusion")


@lru_cache(maxsize=1)
def current():
    path = os.environ.get("BRSOP_CAMERA_PROFILE")
    return CameraProfile(Path(path)) if path else None
