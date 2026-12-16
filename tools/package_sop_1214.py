"""Audit the queue independently, then package only the listed images for labeling."""
import argparse
import csv
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

from dedup_sop_tools import compare, describe
from prepare_sop_1214 import DEFAULT_OUT, write_csv


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def audit(queue):
    rows = read_csv(queue / "manifest.csv")
    if len({row["sha256"] for row in rows}) != len(rows):
        raise ValueError("Duplicate file hashes")
    for view in ("side", "top"):
        subset = [r for r in rows if r["view"] == view]
        features = []
        for row in subset:
            path = queue / row["file"]
            if path.parent != queue / view / "images" / row["split"]:
                raise ValueError(row["file"])
            feature = describe(path, view)
            if feature[0] != row["sha256"]:
                raise ValueError(f"Image changed: {path}")
            features.append(feature)
        for i, j in combinations(range(len(features)), 2):
            if compare(features[i], features[j]):
                raise ValueError((subset[i]["file"], subset[j]["file"]))
        print(view, len(subset), "queue audit passed", flush=True)
    return rows


def package(root, view, rows):
    source = root / "queue" / view
    subset = [r for r in rows if r["view"] == view]
    form = []
    for row in subset:
        record = dict(image=Path(row["file"]).name, split=row["split"], video=row["video"],
                      frame0=row["frame0"], pts_ms=row["pts_ms"], box_review="pending")
        if view == "top":
            record.update(tip_visibility="pending", tip_x_1080="", tip_y_1080="")
        form.append(dict(record, notes=""))
    title = "侧视" if view == "side" else "俯视"
    guide = f"""12 月 14 日实物工位 · {title}工具待标注包
共 {len(subset)} 张 1920×1080 全图，已按拍摄过程划分并去重。
请分别打开 images/train、images/val、images/test，保持原文件名与划分。类别 0 为 tool。
从黄色手柄顶框到金属尖端，包含面板、显示屏和指示灯。平放、错点也标。能推断的小范围遮挡按整机补齐，截边框到画面边缘。
review.csv 中 box_review 可填 boxed（已标工具）、empty（确认无可见工具）、uncertain（待复核）。未审核保持 pending，禁止把未标帧当负样本。
"""
    if view == "top":
        guide += "俯视另记 tip_visibility 为 visible / occluded / absent / uncertain。仅可见时填写金属接触端的原图像素坐标，以左上角为原点。\n"
    guide += "导出 YOLO 矩形到 labels 下对应子目录，或保留原图同名的 X-AnyLabeling JSON。不要将验证集、测试集混入训练。\n"
    target = root / f"tool_{view}_1214.zip"
    for path in (target, source / "review.csv", source / "README.txt"):
        if path.exists():
            raise FileExistsError(path)
    write_csv(source / "review.csv", form)
    (source / "README.txt").write_text(guide, encoding="utf-8-sig")
    with ZipFile(target, "x") as bundle:
        for name in ("classes.txt", "README.txt", "review.csv"):
            bundle.write(source / name, name)
        for row in subset:
            path = root / "queue" / row["file"]
            bundle.write(path, path.relative_to(source).as_posix())
    with ZipFile(target) as bundle:
        if bundle.testzip() or len(bundle.namelist()) != len(subset) + 3:
            raise RuntimeError(f"Broken archive: {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    manifest = audit(args.root / "queue")
    if not args.check_only:
        for camera in ("side", "top"):
            package(args.root, camera, manifest)
