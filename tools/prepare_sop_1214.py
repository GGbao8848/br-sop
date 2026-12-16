"""Rebuild the 2026-12-14 annotation queues and finger references. No labels inferred."""
from local_1214 import load_local
import argparse
import base64
import csv
import json
from pathlib import Path

import cv2 as cv

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE.parent / "datasets" / "sop_1214"
# Each tuple gives the first and last second on the decoded frame counter and stride.
# These windows were chosen by reviewing the action. Actual PTS is recorded separately.
JOBS = {
    0: ("top", "train", [(3, 14, 3), (45, 62, 4), (84, 131, 4),
                         (150, 190, 10), (196, 263, 4), (275, 352, 5)]),
    1: ("top", "train", [(3, 5, 2), (55, 113, 25), (125, 225, 3),
                         (235, 345, 3), (352, 360, 8), (365, 431, 4)]),
    6: ("top", "val", [(2, 127, 3)]),
    9: ("side", "train", [(2, 89, 1)]),
    10: ("side", "train", [(2, 39, 1), (40, 54, 3), (55, 121, 1), (122, 131, 3)]),
    11: ("side", "val", [(2, 6, 2)]),
    12: ("side", "val", [(4, 26, 11), (29, 61, 2), (78, 105, 22),
                         (106, 143, 1), (144, 166, 4), (181, 206, 12),
                         (234, 317, 21), (324, 350, 4)]),
    14: ("side", "test", [(2, 93, 1)]),
    15: ("side", "train", [(2, 55, 1), (58, 92, 9)]),
    16: ("top", "test", [(2, 94, 2)]),
    17: ("top", "train", [(2, 55, 1), (60, 93, 9)]),
}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv.imwrite(str(path), image, [cv.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError(path)


def review_cases(source, folder):
    """Manually paired examples. These times are not a general camera clock offset."""
    # V14 frame, V16 frame, side LED (quarter scale), approximate B template point.
    cases = load_local("cases")
    config = json.loads((folder / "studs.json").read_text(encoding="utf-8"))["B_top"]
    ref = cv.imread(str(folder / "B_top.jpg"))
    rows = []
    for side, top, x, y, point in cases:
        field = "tip_centers_4k" if point.startswith("P") else "nearby_exclusions_4k"
        u, v = config[field][int(point[1:])-1]
        rows.append(dict(side_frame0=side, top_frame0=top, side_led_x=x*4, side_led_y=y*4,
                         ref_x=u, ref_y=v, point=point, status="candidate"))
        save(folder / "cases" / f"{point}_ref.jpg", ref[v-320:v+160, u-320:u+320])
    for source_id, view in [(14, "side"), (16, "top")]:
        cap = cv.VideoCapture(str(source / load_local("NAMES")[source_id]), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 6])
        wanted = {r[f"{view}_frame0"]: r for r in rows}
        for k in range(max(wanted) + 1):
            if not cap.grab():
                raise RuntimeError((source_id, k))
            if k not in wanted:
                continue
            row = wanted[k]
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError((source_id, k))
            row[f"{view}_pts_ms"] = round(cap.get(cv.CAP_PROP_POS_MSEC), 2)
            if view == "side":
                x, y = row["side_led_x"], row["side_led_y"]
                crop = frame[y-180:y+300, x-320:x+320]
            else:
                x, y = row["ref_x"], row["ref_y"]
                crop = frame[y-320:y+160, x-320:x+320]
            save(folder / "cases" / f"{row['point']}_{view}.jpg", crop)
        cap.release()
    write_csv(folder / "cases.csv", rows)


def review_page(folder):
    """Embed the four reference frames and the 44 evidence crops for offline review."""
    html = (HERE / "review_studs.html").read_text(encoding="utf-8")
    data = (folder / "studs.json").read_text(encoding="utf-8")
    images = {}
    for name in json.loads(data):
        for pic in [folder / f"{name}.jpg"] + [
            folder / "evidence" / f"{name}_P{j:02}.jpg" for j in range(1, 12)
        ]:
            images[pic.name] = "data:image/jpeg;base64," + base64.b64encode(pic.read_bytes()).decode()
    with (folder / "cases.csv").open(encoding="utf-8-sig", newline="") as handle:
        examples = list(csv.DictReader(handle))
    for row in examples:
        for view in ("side", "top", "ref"):
            pic = folder / "cases" / f"{row['point']}_{view}.jpg"
            images[pic.name] = "data:image/jpeg;base64," + base64.b64encode(pic.read_bytes()).decode()
    html = html.replace("__CASES__", json.dumps(examples))
    html = html.replace("__CONFIG__", data).replace("__PICTURES__", json.dumps(images))
    (folder / "review.html").write_text(html, encoding="utf-8")


def build(source, root):
    cfg = load_local("studs")
    refs = {c["source"]: (key, c) for key, c in cfg.items()}
    missing = [name for name in load_local("NAMES") if not (source / name).is_file()]
    if missing:
        raise FileNotFoundError(missing)
    root.mkdir(parents=True, exist_ok=True)
    rows, metadata, points = [], [], []
    for i in [15, 9, 10, 14, 13, 17, 12, 11, 16, 6, 0, 1, 2, 3, 4, 5, 7, 8]:
        path = source / load_local("NAMES")[i]
        c = cv.VideoCapture(str(path), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 6])
        if not c.isOpened() or abs(c.get(cv.CAP_PROP_FPS) - 25) > 0.01:
            raise ValueError(path)
        view, split, windows = JOBS.get(i, ("side" if i in (7, 8) else "top", "reserve", []))
        if i == 13:
            split = "reference"
        sample = {s * 25 for start, end, step in windows for s in range(start, end + 1, step)}
        wanted = set(sample)
        if i in refs:
            key, config = refs[i]
            wanted.update(config["finger_frames"] + [config["reference_frame"]])
        width, height, n = (int(c.get(j)) for j in (3, 4, 7))
        metadata.append(dict(video=f"V{i:02}", file=path.name, camera=view, queue=split,
                             width=width, height=height, fps=25, nominal_frames=n,
                             nominal_seconds=n / 25, selected=len(sample), bytes=path.stat().st_size))
        # Sequential decoding avoids broken seek positions at the leading HEVC GOP.
        pts = {}
        for k in range(max(wanted, default=-1) + 1):
            if not c.grab():
                raise RuntimeError(f"{path.name} failed at {k}")
            if k not in wanted:
                continue
            ok, frame = c.retrieve()
            if not ok or (width, height) != (3840, 2160):
                raise ValueError((path, k))
            pts[k] = round(c.get(cv.CAP_PROP_POS_MSEC), 2)
            if k in sample:
                name = f"{view}/images/{split}/d1214_v{i:02}_f{k:05}.jpg"
                save(root / "_candidates" / name, cv.resize(frame, (1920, 1080), interpolation=cv.INTER_AREA))
                rows.append(dict(file=name, video=f"V{i:02}", source=path.name,
                                 frame0=k, pts_ms=pts[k], split=split, view=view, status="unreviewed"))
            if i in refs:
                if k == config["reference_frame"]:
                    save(root / "calibration" / f"{key}.jpg", frame)
                if k in config["finger_frames"]:
                    j = config["finger_frames"].index(k)
                    x, y = config["tip_centers_4k"][j]
                    crop = frame[y-220:y+140, x-240:x+240]
                    save(root / "calibration" / "evidence" / f"{key}_P{j+1:02}.jpg", crop)
                    points.append(dict(view=key, id=f"P{j+1:02}", x_4k=x, y_4k=y,
                                       x_1080=x/2, y_1080=y/2, source=path.name,
                                       reference_frame0=config["reference_frame"],
                                       finger_frame0=k, finger_pts_ms=pts[k], status="draft"))
        c.release()
        if i in refs:
            config.update(file=path.name, reference_pts_ms=pts[config["reference_frame"]],
                          finger_pts_ms=[pts[f] for f in config["finger_frames"]])
        print(i, view, split, len(sample), flush=True)
    write_csv(root / "videos.csv", sorted(metadata, key=lambda x: x["video"]))
    write_csv(root / "_candidates" / "manifest.csv", sorted(rows, key=lambda x: x["file"]))
    write_csv(root / "calibration" / "studs.csv", sorted(points, key=lambda x: (x["view"], x["id"])))
    (root / "calibration" / "studs.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    review_cases(source, root / "calibration")
    review_page(root / "calibration")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        ap.error("Choose a new directory to avoid touching existing annotations.")
    cv.setNumThreads(2)
    build(args.source, args.out)
