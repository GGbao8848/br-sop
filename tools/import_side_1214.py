"""Import paired SAM3 exports, keeping only images with validated tool boxes."""
import argparse
import csv
import hashlib
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

# Matched by location and crop difference, then reviewed side by side.
# Keep the sharper example in each repeated top-camera pose.
TOP_DUPLICATES = {
    "d1214_v16_f00350": "d1214_v16_f00150",
    "d1214_v16_f02300": "d1214_v16_f02350",
    "d1214_v00_f01225": "d1214_v00_f01325",
    **{f"d1214_v17_f{f:05d}": "d1214_v17_f01375" for f in (1500,1725,1950,2175)},
}

def csv_out(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def validate(archive, queue, view="side"):
    # Keep imports reproducible after empty frames are moved out of the queue.
    backup = queue.parent / f"audit_{view}_v1"
    manifest = backup / "before/manifest.csv"
    if not manifest.exists():
        manifest = queue / "manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["view"] == view]
    expected = {Path(r["file"]).stem for r in rows}
    if len(rows) != len(expected):
        raise ValueError("Duplicate image names")
    with zipfile.ZipFile(archive) as z:
        for ext in ("xml", "json"):
            names = [Path(n).stem for n in z.namelist() if n.endswith("." + ext)]
            if set(names) != expected or len(names) != len(expected):
                raise ValueError(f"{ext} names do not match the {view} image queue")
        for idx, row in enumerate(rows):
            rel = Path(row["file"])
            if row["split"] not in ("train", "val", "test") or rel.parent != Path(view, "images") / row["split"]:
                raise ValueError(rel)
            source = queue / rel
            if not source.is_file():
                source = backup / "excluded" / rel
            if hashlib.sha256(source.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Changed image: {rel}")
            xml = ET.fromstring(z.read(f"xml/{rel.stem}.xml"))
            js = json.loads(z.read(f"json/{rel.stem}.json"))
            objs = xml.findall("object")
            if not (xml.findtext("filename") == js["imagePath"] == rel.name
                    and xml.findtext("path").endswith("/" + rel.relative_to(view).as_posix())
                    and int(xml.findtext("size/width")) == js["imageWidth"] == 1920
                    and int(xml.findtext("size/height")) == js["imageHeight"] == 1080
                    and len(objs) == len(js["annotations"]) == len(js["shapes"]) <= 1):
                raise ValueError(f"Annotation mismatch: {rel}")
            extra = dict(review_id=idx, box="", score="", decision="exclude_empty")
            if objs:
                obj = objs[0]
                box = [int(obj.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax")]
                x, y, u, v = box
                score = float(obj.findtext("confidence"))
                ann = js["annotations"][0]
                if not (obj.findtext("name") == ann["label"] == js["shapes"][0]["label"] == "tool"
                        and ann["bbox_xyxy"] == box and abs(ann["score"] - score) < 1e-5
                        and 0 <= x < u <= 1920 and 0 <= y < v <= 1080):
                    raise ValueError(f"Box mismatch: {rel}")
                extra.update(box=box, score=score, decision="keep")
            row.update(extra)
    return rows


def build(archive, queue, dest, audit, view="side"):
    rows = validate(archive, queue, view)
    if view == "top":
        records = {Path(r["file"]).stem: r for r in rows}
        for name, other in TOP_DUPLICATES.items():
            r, kept = records[name], records[other]
            assert r["split"] == kept["split"] and r["box"] and kept["box"]
            r["decision"] = "exclude_near"
            r["duplicate_of"] = other + ".jpg"
        for r in rows:
            r.setdefault("duplicate_of", "")
    dest.mkdir(parents=True, exist_ok=False)
    audit.mkdir(parents=True, exist_ok=True)
    csv_out(audit / "review_all.csv", rows)
    csv_out(audit / "excluded.csv", [r for r in rows if r["decision"] != "keep"])
    kept = [r for r in rows if r["decision"] == "keep"]
    (dest / "annotations").mkdir()
    (dest / "classes.txt").write_text("tool\n", encoding="utf-8")
    (dest / "data.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 1\nnames: [tool]\n",
        encoding="utf-8")
    for split in ("train", "val", "test"):
        images, anns = [], []
        for folder in ("images", "labels"):
            (dest / folder / split).mkdir(parents=True)
        for row in kept:
            if row["split"] != split:
                continue
            name = Path(row["file"]).name
            shutil.copyfile(queue / row["file"], dest / "images" / split / name)
            x, y, u, v = row["box"]
            w, h = u-x, v-y
            coords = [(u+x)/3840, (y+v)/2160, w/1920, h/1080]
            label = "0 " + " ".join(f"{n:.9f}" for n in coords)
            (dest / "labels" / split / Path(name).with_suffix(".txt")).write_text(label + "\n")
            i = len(images) + 1
            images.append(dict(id=i, file_name=name, width=1920, height=1080))
            anns.append(dict(id=i, image_id=i, category_id=1, bbox=[x, y, w, h],
                             area=w*h, iscrowd=0, segmentation=[]))
            row["file"] = f"images/{split}/{name}"
            row["status"] = "SAM3_checked"
        data = dict(info={}, licenses=[], images=images, annotations=anns,
                    categories=[dict(id=1, name="tool", supercategory="none")])
        (dest / "annotations" / (split+".json")).write_text(json.dumps(data))
    csv_out(dest / "manifest.csv", kept)
    stats = {s: dict(Counter(r["decision"] for r in rows if r["split"] == s))
             for s in ("train", "val", "test")}
    stats.update(source_zip=archive.name, sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
    (dest / "stats.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--queue", type=Path, default=Path("datasets/sop_1214/queue"))
    p.add_argument("--view", choices=["side", "top"], default="side")
    p.add_argument("--dest", type=Path)
    p.add_argument("--audit", type=Path)
    args = p.parse_args()
    build(args.archive, args.queue, args.dest or Path(f"datasets/sop_tool_{args.view}_1214"),
          args.audit or args.queue.parent / f"audit_{args.view}_v1", args.view)
