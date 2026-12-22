#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""YOLOX (Apache-2.0) + OpenVINO + 海康 RTSP 实时检测

复用 yolox_bench.py 里的预处理 / decode / NMS，避免在交付物里
引入 Ultralytics（AGPL-3.0）。

用法：
  set CAMERA_PASSWORD=你的密码
  .venv-yolox\\Scripts\\python.exe tools/yolox_rtsp.py --bench-seconds 10
  .venv-yolox\\Scripts\\python.exe tools/yolox_rtsp.py --model custom.onnx --size 640 --names data.yaml
"""

import argparse
import getpass
import os
import sys
import time
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(Path(__file__).resolve().parent))

# 必须在 import cv2 之前设置：OpenCV 的 FFmpeg 后端读取该变量
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay",
)

import cv2
import numpy as np
import openvino as ov

from yolox_bench import COCO_NAMES, decode, postprocess, preprocess


def class_color(cls_id):
    rng = np.random.default_rng(int(cls_id) + 7)
    return tuple(int(v) for v in rng.integers(50, 255, 3))


def detect(compiled, out_port, img, size, conf, iou, *, request=None):
    x, ratio, pad = preprocess(img, size, compiled)
    t0 = time.perf_counter()
    if request is None:
        out = compiled([x])[out_port]
    else:
        # Single owner per model. decode copies the output before the next call.
        out = request.infer([x], share_inputs=True, share_outputs=True)[out_port]
    infer_ms = (time.perf_counter() - t0) * 1000
    boxes, scores, cls = decode(out, size, conf)
    boxes, scores, cls = postprocess(boxes, scores, cls, ratio, pad, iou)
    return boxes, scores, cls, infer_ms


def draw(img, boxes, scores, cls, names, conf_thr):
    vis = img.copy()
    for (x1, y1, x2, y2), s, c in zip(boxes, scores, cls):
        if s < conf_thr:
            continue
        color = class_color(c)
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        label = f"{names[int(c)]} {s:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        y_top = max(int(y1) - th - 6, 0)
        cv2.rectangle(vis, (int(x1), y_top), (int(x1) + tw + 4, y_top + th + 6), color, -1)
        cv2.putText(
            vis, label, (int(x1) + 2, y_top + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA,
        )
    return vis


def build_url(args):
    if args.rtsp:
        return args.rtsp
    pwd = args.password or os.environ.get("CAMERA_PASSWORD") or getpass.getpass("相机密码: ")
    return (
        f"rtsp://{quote(args.user, safe='')}:{quote(pwd, safe='')}"
        f"@{args.ip}:{args.port}/Streaming/Channels/{args.channel}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rtsp", default="", help="完整 RTSP 地址，填写后忽略 ip/channel")
    ap.add_argument("--ip", default="192.168.1.64")
    ap.add_argument("--port", default=554, type=int)
    ap.add_argument("--user", default="admin")
    ap.add_argument("--password", default="", help="建议用环境变量 CAMERA_PASSWORD")
    ap.add_argument("--channel", default="102", help="101=主码流，102=子码流")
    ap.add_argument("--model", default=str(ROOT / "yolox_s.onnx"))
    ap.add_argument("--size", default=640, type=int)
    ap.add_argument("--names", default="coco80", help="coco80、逗号分隔类名，或 data.yaml 路径")
    ap.add_argument("--device", default="", help="GPU / CPU（空=自动优先 GPU）")
    ap.add_argument("--conf", default=0.30, type=float)
    ap.add_argument("--iou", default=0.45, type=float)
    ap.add_argument("--warmup", default=30, type=int, help="先丢弃 N 帧等码流稳定")
    ap.add_argument("--bench-seconds", default=0, type=float, help=">0 时循环检测并统计 FPS")
    ap.add_argument("--out", default="yolox_rtsp_demo.jpg")
    ap.add_argument("--bench-out", default="yolox_rtsp_bench.jpg")
    args = ap.parse_args()

    if args.names == "coco80":
        names = COCO_NAMES
    else:
        from class_names import parse_names

        names = parse_names(args.names)

    url = build_url(args)
    model_path = Path(args.model)
    if not model_path.exists():
        raise SystemExit(f"模型不存在: {model_path}")

    core = ov.Core()
    device = args.device or ("GPU" if "GPU" in core.available_devices else "CPU")
    model = core.read_model(str(model_path))
    inp = model.input(0)
    if inp.partial_shape.is_dynamic:
        model.reshape({inp: [1, 3, args.size, args.size]})
    compiled = core.compile_model(model, device)
    out_port = compiled.output(0)
    print(f"[OpenVINO] {model_path.name}  size={args.size}  device={device}")

    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit("[RTSP] 打开失败：检查密码、码流编号、网络")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"[RTSP] 已连接: {w}x{h} @ {fps:.1f}fps")

    frame = None
    for _ in range(args.warmup):
        ok, f = cap.read()
        if ok:
            frame = f
        else:
            time.sleep(0.02)
    if frame is None:
        cap.release()
        raise SystemExit("[RTSP] 没有读到画面")

    boxes, scores, cls, infer_ms = detect(compiled, out_port, frame, args.size, args.conf, args.iou)
    dets = sorted(zip(cls, scores), key=lambda z: -z[1])
    print(f"[YOLOX] 单帧推理 {infer_ms:.1f} ms，检出 {len(boxes)} 个目标")
    for c, s in dets[:10]:
        print(f"  - {names[int(c)]:<14} conf={float(s):.2f}")
    vis = draw(frame, boxes, scores, cls, names, args.conf)
    cv2.imwrite(args.out, vis)
    cv2.imwrite("yolox_rtsp_demo_raw.jpg", frame)
    print(f"[OUT] {args.out} / yolox_rtsp_demo_raw.jpg")

    x, _, _ = preprocess(frame, args.size, compiled)
    compiled([x])[out_port]
    t0 = time.perf_counter()
    iters = 30
    for _ in range(iters):
        compiled([x])[out_port]
    pure_ms = (time.perf_counter() - t0) / iters * 1000
    print(f"[YOLOX] 纯推理 {pure_ms:.1f} ms/帧 = {1000 / pure_ms:.1f} FPS")

    if args.bench_seconds > 0:
        n = 0
        infer_sum = 0.0
        t_start = time.perf_counter()
        deadline = t_start + args.bench_seconds
        last_vis = None
        while time.perf_counter() < deadline:
            ok, f = cap.read()
            if not ok:
                break
            b, s, c, ms = detect(compiled, out_port, f, args.size, args.conf, args.iou)
            infer_sum += ms
            last_vis = draw(f, b, s, c, names, args.conf)
            n += 1
        elapsed = time.perf_counter() - t_start
        cap_fps = n / elapsed if elapsed else 0
        print(
            f"[实时] {n} 帧 / {elapsed:.1f}s = {cap_fps:.1f} FPS，"
            f"平均推理 {infer_sum / max(n, 1):.1f} ms"
        )
        if last_vis is not None:
            cv2.imwrite(args.bench_out, last_vis)
            print(f"[OUT] {args.bench_out}")

    cap.release()


if __name__ == "__main__":
    main()
