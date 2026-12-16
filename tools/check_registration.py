"""Check the overhead registration prototype on the deduplicated queue."""
import argparse
import csv
from collections import Counter

import cv2 as cv
from locate_studs import Locator
from prepare_sop_1214 import DEFAULT_OUT, write_csv
from pathlib import Path


def run(root):
    cv.setNumThreads(4)
    locator = Locator(root / "calibration")
    queue = root / "queue"
    with (queue / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["view"] == "top"]
    report = []
    for row in rows:
        result = locator.locate(cv.imread(str(queue / row["file"]))) or {}
        record = dict(file=row["file"], video=row["video"], pts_ms=row["pts_ms"],
                      template=result.get("template", "unknown"), inliers=result.get("inliers", 0),
                      median_inlier_px=result.get("median_inlier_px", ""))
        for j, point in enumerate(result.get("points", [("", "")] * 11)):
            for axis, coord in zip("xy", point):
                record[f"P{j+1:02}_{axis}"] = round(coord, 2) if coord != "" else ""
        report.append(record)
    write_csv(root / "calibration" / "registration.csv", report)
    print(Counter((r["video"], r["template"]) for r in report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_OUT)
    run(parser.parse_args().root)
