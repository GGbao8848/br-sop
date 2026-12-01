"""把 Ultralytics YOLO 格式数据集（images + txt 标签）转成 YOLOX 需要的 COCO json。

用法示例:
    # 显式指定目录（coco128 这种没有 data.yaml 的）
    python yolo2coco.py --images datasets/coco128/images/train2017 \
        --labels datasets/coco128/labels/train2017 --names coco80 \
        --out datasets/coco128/annotations/train2017.json

    # 你自己的数据集（有 data.yaml）
    python yolo2coco.py --data datasets/my_sop/data.yaml --split train \
        --out datasets/my_sop/annotations/train.json

    python yolo2coco.py --data datasets/my_sop/data.yaml --split val \
        --out datasets/my_sop/annotations/val.json
"""
import argparse
import json
from pathlib import Path

import cv2
import yaml

COCO80 = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_names(spec):
    if spec == "coco80":
        return COCO80
    p = Path(spec)
    if p.exists():
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        names = data["names"]
        if isinstance(names, dict):
            return [names[k] for k in sorted(names, key=int)]
        return list(names)
    return [x.strip() for x in spec.split(",") if x.strip()]


def resolve_from_yaml(data_path, split):
    data = yaml.safe_load(Path(data_path).read_text(encoding="utf-8"))
    root = Path(data_path).resolve().parent
    if data.get("path"):
        root = (root / data["path"]).resolve()
    if split not in data:
        raise SystemExit(f"data.yaml 里没有 split: {split}")
    img_dir = (root / data[split]).resolve()
    label_dir = Path(str(img_dir).replace("images", "labels"))
    names = data["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]
    return img_dir, label_dir, list(names)


def convert(img_dir, label_dir, names, out_path):
    img_dir = Path(img_dir)
    label_dir = Path(label_dir)
    if not img_dir.is_dir():
        raise SystemExit(f"图片目录不存在: {img_dir}")
    if not label_dir.is_dir():
        raise SystemExit(f"标签目录不存在: {label_dir}")

    categories = [{"id": i + 1, "name": n, "supercategory": "none"} for i, n in enumerate(names)]
    images, annotations = [], []
    ann_id = 1
    skipped = 0

    for img_path in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS):
        img = cv2.imread(str(img_path))
        if img is None:
            skipped += 1
            continue
        h, w = img.shape[:2]
        image_id = len(images) + 1
        images.append({"id": image_id, "file_name": img_path.name, "width": w, "height": h})

        label_path = label_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            continue
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cls = int(float(parts[0]))
            cx, cy, bw, bh = map(float, parts[1:5])
            x = (cx - bw / 2) * w
            y = (cy - bh / 2) * h
            bw, bh = bw * w, bh * h
            x1, y1 = max(0.0, x), max(0.0, y)
            x2, y2 = min(float(w), x + bw), min(float(h), y + bh)
            bw, bh = x2 - x1, y2 - y1
            if bw <= 1 or bh <= 1:
                continue
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": cls + 1,
                    "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                    "area": round(bw * bh, 2),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    coco = {
        "info": {"description": "converted from YOLO format", "version": "1.0"},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(coco), encoding="utf-8")
    print(f"图片 {len(images)} 张, 标注 {len(annotations)} 个, 类别 {len(categories)} 个, 跳过损坏图 {skipped} 张")
    print(f"已保存: {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="Ultralytics data.yaml（可选）")
    ap.add_argument("--split", default="train")
    ap.add_argument("--images", help="图片目录")
    ap.add_argument("--labels", help="标签目录")
    ap.add_argument("--names", default="coco80", help="'coco80'、逗号分隔的类名，或 data.yaml 路径")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.data:
        img_dir, label_dir, names = resolve_from_yaml(args.data, args.split)
    else:
        if not args.images:
            raise SystemExit("需要 --data 或 --images")
        img_dir = args.images
        label_dir = args.labels or str(Path(args.images).parent.parent / "labels" / Path(args.images).name)
        names = parse_names(args.names)
    convert(img_dir, label_dir, names, args.out)


if __name__ == "__main__":
    main()
