"""YOLOX (Apache-2.0) OpenVINO 推理基准 —— 交付客户用的免 AGPL 方案。

用法:
    python tools/yolox_bench.py                 # 跑 YOLOX-S 640 + YOLOX-Tiny 416
    python tools/yolox_bench.py --image a.jpg   # 指定图片

模型来源: Megvii-BaseDetection/YOLOX 官方 release 0.1.1rc0 (Apache-2.0)
"""
import argparse
from functools import lru_cache
import json
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import openvino as ov

ROOT = Path(__file__).resolve().parents[0]
BASE = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/"
MODELS = {
    "yolox_s": {"file": "yolox_s.onnx", "size": 640, "size_bytes": 35_000_000},
    "yolox_tiny": {"file": "yolox_tiny.onnx", "size": 416, "size_bytes": 20_000_000},
}
COCO_NAMES = [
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


def download(name, spec):
    path = ROOT / spec["file"]
    if path.exists() and path.stat().st_size > spec["size_bytes"] * 0.5:
        return path
    print(f"下载 {spec['file']} ...")
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(BASE + spec["file"], tmp)
    tmp.replace(path)
    print(f"  完成: {path.stat().st_size / 1e6:.1f} MB")
    return path


def letterbox(img, size):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (size - nw) / 2, (size - nh) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, r, (left, top)


def preprocess(img, size, compiled=None):
    # The 1214 training pipeline uses YOLOX's native top-left BGR transform.
    # Only graphs exported with the explicit input name opt in.
    if compiled is not None and "images_bgr_topleft" in compiled.input(0).get_names():
        h, w = img.shape[:2]
        ratio = min(size / h, size / w)
        nw, nh = max(1, int(w * ratio)), max(1, int(h * ratio))
        padded = np.full((size, size, 3), 114, dtype=np.uint8)
        padded[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = np.ascontiguousarray(padded.transpose(2, 0, 1), dtype=np.float32)
        return x[None], ratio, (0, 0)
    padded, ratio, pad = letterbox(img, size)  # BGR
    x = padded[:, :, ::-1].transpose(2, 0, 1)  # BGR -> RGB, HWC -> CHW
    return np.ascontiguousarray(x, dtype=np.float32)[None], ratio, pad


@lru_cache(maxsize=4)
def _grid(size):
    strides = [8, 16, 32]
    grids, expanded = [], []
    for s in strides:
        hs, ws = size // s, size // s
        xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
        grid = np.stack((xv, yv), 2).reshape(1, -1, 2)
        grids.append(grid)
        expanded.append(np.full((1, grid.shape[1], 1), s))
    grids = np.concatenate(grids, 1).astype(np.float32)
    expanded = np.concatenate(expanded, 1).astype(np.float32)

    return grids[0], expanded[0]


def decode(outputs, size, conf_thr=0.30):
    """YOLOX 原始输出 [1, N, 85] -> xyxy, score, class。"""
    # Boolean indexing owns the selected rows even with shared OpenVINO outputs.
    raw = outputs[0]
    mask = raw[:, 4] > conf_thr
    out = raw[mask]
    grids, expanded = _grid(size)
    stride = expanded[mask]
    out[:, :2] = (out[:, :2] + grids[mask]) * stride
    out[:, 2:4] = np.exp(out[:, 2:4]) * stride
    obj, cls_scores = out[:, 4], out[:, 5:]
    if len(out) == 0:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)

    cls = cls_scores.argmax(1)
    score = obj * cls_scores[np.arange(len(cls_scores)), cls]
    keep = score > conf_thr
    out, score, cls = out[keep], score[keep], cls[keep]

    boxes = np.empty((len(out), 4), dtype=np.float32)
    boxes[:, 0] = out[:, 0] - out[:, 2] / 2
    boxes[:, 1] = out[:, 1] - out[:, 3] / 2
    boxes[:, 2] = out[:, 0] + out[:, 2] / 2
    boxes[:, 3] = out[:, 1] + out[:, 3] / 2
    return boxes, score, cls


def nms(boxes, scores, iou_thr=0.45):
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / (area_i + area_r - inter + 1e-9)
        order = rest[iou < iou_thr]
    return np.array(keep, dtype=int)


def postprocess(boxes, scores, cls, ratio, pad, iou_thr=0.45):
    keep_all = []
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        keep = nms(boxes[idx], scores[idx], iou_thr)
        keep_all.append(idx[keep])
    if not keep_all:
        return boxes, scores, cls
    keep = np.concatenate(keep_all)
    boxes, scores, cls = boxes[keep], scores[keep], cls[keep]
    # 还原到原图坐标
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad[0]) / ratio
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad[1]) / ratio
    return boxes, scores, cls


def run_model(spec, img, device, iters=50):
    path = Path(spec["file"])
    if not path.exists():
        path = download(spec["file"], spec)
    core = ov.Core()
    model = core.read_model(str(path))
    inp = model.input(0)
    if inp.partial_shape.is_dynamic:
        model.reshape({inp: [1, 3, spec["size"], spec["size"]]})
    compiled = core.compile_model(model, device)
    out_port = compiled.output(0)

    x, ratio, pad = preprocess(img, spec["size"], compiled)

    def infer():
        return compiled([x])[out_port]

    raw = infer()
    for _ in range(5):
        infer()

    # 纯推理
    t0 = time.perf_counter()
    for _ in range(iters):
        infer()
    infer_ms = (time.perf_counter() - t0) / iters * 1000

    # 端到端（前处理 + 推理 + 解码 + NMS）
    t0 = time.perf_counter()
    for _ in range(iters):
        xx, rr, pp = preprocess(img, spec["size"], compiled)
        out = compiled([xx])[out_port]
        b, s, c = decode(out, spec["size"])
        postprocess(b, s, c, rr, pp)
    e2e_ms = (time.perf_counter() - t0) / iters * 1000

    boxes, scores, cls = decode(raw, spec["size"])
    boxes, scores, cls = postprocess(boxes, scores, cls, ratio, pad)
    names = spec.get("names") or COCO_NAMES
    return {
        "model": spec["file"],
        "input": spec["size"],
        "device": device,
        "infer_ms": round(infer_ms, 1),
        "infer_fps": round(1000 / infer_ms, 1),
        "e2e_ms": round(e2e_ms, 1),
        "e2e_fps": round(1000 / e2e_ms, 1),
        "detections": len(boxes),
        "top": [
            {"class": names[int(c)], "conf": round(float(s), 2)}
            for c, s in sorted(zip(cls, scores), key=lambda z: -z[1])[:5]
        ],
        "_boxes": boxes,
        "_scores": scores,
        "_cls": cls,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=str(ROOT / "bus.jpg"))
    ap.add_argument("--model", help="自定义 YOLOX ONNX 路径（训练后导出）")
    ap.add_argument("--size", type=int, default=640, help="自定义模型输入尺寸，默认 640")
    ap.add_argument("--names", default="coco80", help="'coco80'、逗号分隔类名，或 data.yaml 路径")
    args = ap.parse_args()

    if not Path(args.image).exists():
        print("下载测试图片 bus.jpg ...")
        urllib.request.urlretrieve("https://ultralytics.com/images/bus.jpg", args.image)

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"读不到图片: {args.image}")

    if args.model:
        from class_names import parse_names

        models = {
            "custom": {
                "file": args.model,
                "size": args.size,
                "size_bytes": 0,
                "names": parse_names(args.names),
            }
        }
    else:
        models = MODELS

    core = ov.Core()
    devices = ["CPU"] + (["GPU"] if "GPU" in core.available_devices else [])

    results = []
    for name, spec in models.items():
        for dev in devices:
            try:
                r = run_model(spec, img, dev)
                boxes, scores, cls = r.pop("_boxes"), r.pop("_scores"), r.pop("_cls")
                print(
                    f"{name:12s} {dev:4s}  纯推理 {r['infer_ms']:6.1f} ms ({r['infer_fps']:5.1f} FPS) | "
                    f"端到端 {r['e2e_ms']:6.1f} ms ({r['e2e_fps']:5.1f} FPS) | 检出 {r['detections']}"
                )
                if r["top"]:
                    print("              top:", ", ".join(f"{t['class']}={t['conf']}" for t in r["top"]))
                results.append(r)

                if dev == devices[-1]:
                    vis = img.copy()
                    names = spec.get("names") or COCO_NAMES
                    for (x1, y1, x2, y2), s, c in zip(boxes, scores, cls):
                        if s < 0.3:
                            continue
                        color = (0, 200, 0)
                        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                        cv2.putText(
                            vis, f"{names[int(c)]} {s:.2f}", (int(x1), int(y1) - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
                        )
                    out = ROOT / f"{name}_det.jpg"
                    cv2.imwrite(str(out), vis)
                    print(f"              结果图: {out}")
            except Exception as e:  # noqa: BLE001
                print(f"{name:12s} {dev:4s}  失败: {type(e).__name__}: {str(e)[:200]}")

    (ROOT / "yolox_bench_result.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n结果已保存: yolox_bench_result.json")


if __name__ == "__main__":
    main()
