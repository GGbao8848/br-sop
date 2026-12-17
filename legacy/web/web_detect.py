#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""YOLOX + OpenVINO 实时视频检测 Web 前端（Flask + MJPEG）。

启动：
    .venv-yolox\\Scripts\\python.exe legacy/web/web_detect.py --open

无相机时用本地视频测试：
    .venv-yolox\\Scripts\\python.exe legacy/web/web_detect.py --source test.mp4 --open

说明：
- 取流、推理、画框都在后端线程完成，浏览器只接收 MJPEG 画面。
- 相机密码只保存在内存，不写入磁盘；也可用 CAMERA_PASSWORD 环境变量提供。
- 本服务定位为局域网调试前端，默认只监听 127.0.0.1，未加登录认证。
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import threading
import time
import webbrowser
from collections import deque
from pathlib import Path
from urllib.parse import quote

# 必须在 import cv2 之前设置，OpenCV 的 FFmpeg 后端会读取
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay",
)

import cv2
import openvino as ov
from flask import Flask, Response, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = Path(__file__).resolve().with_name("static")
sys.path.insert(0, str(ROOT / "tools"))

from yolox_bench import COCO_NAMES
from yolox_rtsp import detect, draw

AVAILABLE_DEVICES = ov.Core().available_devices
DEFAULT_DEVICE = "GPU" if "GPU" in AVAILABLE_DEVICES else "CPU"

app = Flask(__name__, static_folder=str(WEB_DIR), static_url_path="/static")
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0


class SafeNames(list):
    """类别名不足时用 class_N 兜底，避免自定义模型索引越界。"""

    def __getitem__(self, index):
        try:
            return super().__getitem__(index)
        except (IndexError, TypeError):
            return f"class_{index}"


class AppState:
    def __init__(self):
        self.lock = threading.Lock()
        self.phase = "idle"
        self.error = ""
        self.model = ""
        self.device = ""
        self.size = 0
        self.resolution = ""
        self.camera_fps = 0.0
        self.processed_fps = 0.0
        self.infer_ms = 0.0
        self.detections = []
        self.frames = 0
        self.started_at = 0.0
        self.last_frame_at = 0.0

    def update(self, **kwargs):
        with self.lock:
            for key, value in kwargs.items():
                setattr(self, key, value)

    def snapshot(self):
        with self.lock:
            return {
                "phase": self.phase,
                "error": self.error,
                "model": self.model,
                "device": self.device,
                "size": self.size,
                "resolution": self.resolution,
                "camera_fps": round(self.camera_fps, 1),
                "processed_fps": round(self.processed_fps, 1),
                "infer_ms": round(self.infer_ms, 1),
                "detections": list(self.detections),
                "frames": self.frames,
                "uptime": round(time.time() - self.started_at, 1) if self.started_at else 0,
                "last_frame_ms": (
                    round((time.time() - self.last_frame_at) * 1000)
                    if self.last_frame_at
                    else None
                ),
            }


class FrameBroker:
    """向多个 MJPEG 客户端广播最新一帧，慢客户端自动跳帧。"""

    def __init__(self):
        self.cond = threading.Condition()
        self.jpeg = None
        self.seq = 0

    def publish(self, jpeg: bytes):
        with self.cond:
            self.jpeg = jpeg
            self.seq += 1
            self.cond.notify_all()

    def get(self):
        with self.cond:
            return self.jpeg

    def wait_next(self, last_seq):
        with self.cond:
            if self.seq == last_seq:
                self.cond.wait(1.0)
            if self.jpeg is not None and self.seq != last_seq:
                return self.seq, self.jpeg
            return None

    def clear(self):
        with self.cond:
            self.jpeg = None
            self.seq += 1
            self.cond.notify_all()


class Pipeline:
    """独立采集线程 + 推理线程，只处理最新帧，避免 RTSP 缓冲累积。"""

    def __init__(self, state: AppState, broker: FrameBroker):
        self.state = state
        self.broker = broker
        self.stop_event = threading.Event()
        self.frame_cond = threading.Condition()
        self.latest_frame = None
        self.frame_seq = 0
        self.capture = None
        self.capture_thread = None
        self.infer_thread = None
        self.compiled = None
        self.out_port = None
        self.size = 640
        self.names = SafeNames(COCO_NAMES)
        self.conf = 0.30
        self.iou = 0.45
        self.source = ""
        self.is_file = False
        self.device = DEFAULT_DEVICE
        self.model_name = ""

    def start(self, source, model_path, device, conf, iou, names, fallback_size=640):
        core = ov.Core()
        devices = core.available_devices
        if device == "AUTO":
            device = "GPU" if "GPU" in devices else "CPU"
        if device not in devices:
            raise RuntimeError(
                f"OpenVINO 设备 {device} 不可用，可用设备: {', '.join(devices)}"
            )

        model_path = Path(model_path)
        if not model_path.exists():
            raise RuntimeError(f"模型不存在: {model_path.name}")

        model = core.read_model(str(model_path))
        inp = model.input(0)
        size = int(fallback_size)
        try:
            shape = inp.get_shape()
        except Exception:
            shape = None
        if shape is not None and len(shape) == 4:
            height, width = int(shape[2]), int(shape[3])
            if height > 0 and width > 0:
                if height != width:
                    raise RuntimeError(f"模型输入不是方形: {width}x{height}")
                size = height
        else:
            model.reshape({inp: [1, 3, size, size]})

        compiled = core.compile_model(model, device)

        self.compiled = compiled
        self.out_port = compiled.output(0)
        self.size = size
        self.names = names
        self.conf = float(conf)
        self.iou = float(iou)
        self.source = str(source)
        self.is_file = Path(self.source).exists()
        self.device = device
        self.model_name = model_path.name

        with self.frame_cond:
            self.latest_frame = None
            self.frame_seq = 0
            self.frame_cond.notify_all()
        self.broker.clear()
        self.state.update(
            phase="connecting",
            error="",
            model=self.model_name,
            device=device,
            size=size,
            resolution="",
            camera_fps=0.0,
            processed_fps=0.0,
            infer_ms=0.0,
            detections=[],
            frames=0,
            started_at=time.time(),
            last_frame_at=0.0,
        )

        self.capture_thread = threading.Thread(
            target=self._capture_loop, name="capture", daemon=True
        )
        self.infer_thread = threading.Thread(
            target=self._infer_loop, name="infer", daemon=True
        )
        self.capture_thread.start()
        self.infer_thread.start()
        print(
            f"[web] start {self.model_name} size={size} device={device} "
            f"source={'file' if self.is_file else 'rtsp'}",
            flush=True,
        )

    def stop(self):
        self.stop_event.set()
        with self.frame_cond:
            self.frame_cond.notify_all()
        cap = self.capture
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        for thread in (self.capture_thread, self.infer_thread):
            if thread is not None and thread.is_alive():
                thread.join(timeout=2.0)
        self.capture = None
        self.capture_thread = None
        self.infer_thread = None
        self.broker.clear()
        self.state.update(
            phase="idle",
            error="",
            detections=[],
            camera_fps=0.0,
            processed_fps=0.0,
            infer_ms=0.0,
            frames=0,
        )

    def _capture_loop(self):
        url = self.source
        is_file = self.is_file
        while not self.stop_event.is_set():
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            if self.stop_event.is_set():
                try:
                    cap.release()
                except Exception:
                    pass
                return
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            self.capture = cap

            if not cap.isOpened():
                try:
                    cap.release()
                except Exception:
                    pass
                self.capture = None
                self.state.update(
                    phase="error",
                    error="RTSP 打开失败：请检查 IP/密码/通道/编码，修正后重新点击“开始检测”",
                )
                break

            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            self.state.update(
                phase="connecting",
                error="",
                resolution=f"{width}x{height}" if width and height else "",
            )

            fps_ema = 0.0
            last_read = time.perf_counter()
            last_state = 0.0
            got_frame = False
            while not self.stop_event.is_set():
                read_start = time.perf_counter()
                try:
                    ok, frame = cap.read()
                except Exception:
                    ok, frame = False, None
                if not ok:
                    if is_file:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        if self.stop_event.wait(0.01):
                            break
                        continue
                    break
                if self.stop_event.is_set():
                    break

                # 本地视频按原帧率播放，避免跑出几百 FPS 的假数据
                if is_file and native_fps > 1:
                    delay = 1.0 / native_fps - (time.perf_counter() - read_start)
                    if delay > 0 and self.stop_event.wait(delay):
                        break

                now = time.perf_counter()
                delta = now - last_read
                last_read = now
                if delta > 0:
                    instant = 1.0 / delta
                    fps_ema = instant if fps_ema == 0 else fps_ema * 0.9 + instant * 0.1

                with self.frame_cond:
                    self.latest_frame = frame
                    self.frame_seq += 1
                    self.frame_cond.notify()

                if now - last_state > 0.25 or not got_frame:
                    last_state = now
                    got_frame = True
                    self.state.update(
                        phase="running",
                        error="",
                        camera_fps=fps_ema,
                        last_frame_at=time.time(),
                    )

            try:
                cap.release()
            except Exception:
                pass
            self.capture = None

            if self.stop_event.is_set():
                break
            if is_file:
                if self.stop_event.wait(0.05):
                    break
            else:
                self.state.update(
                    phase="error",
                    error="视频流中断：请检查相机/网络后重新点击“开始检测”",
                    camera_fps=0.0,
                )
                break

    def _infer_loop(self):
        last_seq = 0
        infer_ema = 0.0
        frames = 0
        frame_times = deque()
        while not self.stop_event.is_set():
            with self.frame_cond:
                while self.frame_seq == last_seq and not self.stop_event.is_set():
                    self.frame_cond.wait(0.5)
                if self.stop_event.is_set():
                    break
                frame = self.latest_frame
                last_seq = self.frame_seq
            if frame is None:
                continue

            try:
                boxes, scores, cls, infer_ms = detect(
                    self.compiled,
                    self.out_port,
                    frame,
                    self.size,
                    self.conf,
                    self.iou,
                )
                if self.stop_event.is_set():
                    break
                vis = draw(frame, boxes, scores, cls, self.names, self.conf)
                ok, jpeg = cv2.imencode(
                    ".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 82]
                )
                if self.stop_event.is_set():
                    break
                if ok:
                    self.broker.publish(jpeg.tobytes())

                now = time.time()
                frame_times.append(now)
                while frame_times and frame_times[0] < now - 1.0:
                    frame_times.popleft()
                infer_ema = (
                    infer_ms if infer_ema == 0 else infer_ema * 0.8 + infer_ms * 0.2
                )
                frames += 1
                detections = [
                    {
                        "name": self.names[int(cls_id)],
                        "conf": round(float(score), 3),
                    }
                    for cls_id, score in sorted(
                        zip(cls, scores), key=lambda item: -item[1]
                    )[:12]
                ]
                self.state.update(
                    phase="running",
                    error="",
                    infer_ms=infer_ema,
                    processed_fps=float(len(frame_times)),
                    detections=detections,
                    frames=frames,
                )
            except Exception as exc:
                self.state.update(phase="error", error=f"推理失败: {exc}")
                print(f"[web] infer error: {exc}", flush=True)
                if self.stop_event.wait(1.0):
                    break


class CameraRuntime:
    """单路相机的状态、画面和 Pipeline。"""

    def __init__(self, cam_id, name):
        self.id = str(cam_id)
        self.name = str(name or cam_id)
        self.state = AppState()
        self.broker = FrameBroker()
        self.pipeline = None
        self.conf = 0.30

    def start(self, source, model_path, device, conf, iou, names, fallback_size=640):
        self.stop()
        pipeline = Pipeline(self.state, self.broker)
        try:
            pipeline.start(
                source, model_path, device, conf, iou, names, fallback_size
            )
        except Exception:
            pipeline.stop()
            raise
        self.pipeline = pipeline
        self.conf = conf

    def stop(self):
        if self.pipeline is not None:
            self.pipeline.stop()
            self.pipeline = None
        self.broker.clear()
        self.state.update(
            phase="idle",
            error="",
            detections=[],
            camera_fps=0.0,
            processed_fps=0.0,
            infer_ms=0.0,
            frames=0,
        )

    def set_conf(self, conf):
        self.conf = conf
        if self.pipeline is not None:
            self.pipeline.conf = conf

    def snapshot(self):
        data = self.state.snapshot()
        data["id"] = self.id
        data["name"] = self.name
        return data


class CameraManager:
    """管理 1-2 路相机，每路独立采集/推理/画面。"""

    def __init__(self):
        self.lock = threading.Lock()
        self.cameras = {}
        self.conf = 0.30
        self.model = ""
        self.device = ""

    def start(self, configs, model_path, device, conf, iou, names, fallback_size=640):
        """configs: [{id, name, source}, ...]；返回 {cam_id: error}。"""
        with self.lock:
            self._stop_all_locked()
            runtimes = {}
            errors = {}
            for cfg in configs:
                runtime = CameraRuntime(cfg["id"], cfg.get("name"))
                try:
                    runtime.start(
                        cfg["source"],
                        model_path,
                        device,
                        conf,
                        iou,
                        names,
                        fallback_size,
                    )
                except Exception as exc:
                    runtime.state.update(
                        phase="error",
                        error=str(exc),
                        model=Path(model_path).name,
                        device=device,
                        size=int(fallback_size),
                    )
                    errors[runtime.id] = str(exc)
                runtimes[runtime.id] = runtime
            self.cameras = runtimes
            self.conf = conf
            self.model = Path(model_path).name
            self.device = device
            return errors

    def _stop_all_locked(self):
        for runtime in self.cameras.values():
            runtime.stop()
        self.cameras = {}

    def stop(self):
        with self.lock:
            self._stop_all_locked()

    def set_conf(self, conf):
        with self.lock:
            self.conf = conf
            for runtime in self.cameras.values():
                runtime.set_conf(conf)

    def get(self, cam_id):
        with self.lock:
            return self.cameras.get(cam_id)

    def snapshot(self):
        with self.lock:
            return {
                cam_id: runtime.snapshot()
                for cam_id, runtime in self.cameras.items()
            }


manager = CameraManager()

SETTINGS = {
    "model": "yolox_s.onnx",
    "device": DEFAULT_DEVICE,
    "conf": 0.30,
    "size": 640,
    "names": SafeNames(COCO_NAMES),
}


def list_models():
    return [path.name for path in sorted(ROOT.glob("*.onnx"))]


def load_names(spec: str):
    if spec == "coco80":
        return SafeNames(COCO_NAMES)
    from class_names import parse_names

    return SafeNames(parse_names(spec))


def build_source(payload):
    source = str(payload.get("source") or "").strip()
    if source:
        if source.startswith("rtsp://") or Path(source).exists():
            return source
        raise ValueError("source 必须是 RTSP 地址或存在的视频文件")

    ip = str(payload.get("ip") or "").strip()
    user = str(payload.get("user") or "").strip()
    if not user:
        raise ValueError("请输入相机账号")
    password = str(payload.get("password") or os.environ.get("CAMERA_PASSWORD") or "")
    channel = str(payload.get("channel") or "102").strip()
    try:
        port = int(payload.get("port") or 554)
    except (TypeError, ValueError):
        raise ValueError("端口必须是数字")

    if not ip or not re.fullmatch(r"[A-Za-z0-9.-]+", ip):
        raise ValueError("相机 IP/主机名格式不正确")
    if not re.fullmatch(r"\d{3}", channel):
        raise ValueError("通道号应为 3 位数字，例如 101/102")
    if not 0 < port < 65536:
        raise ValueError("端口超出范围")
    if not password:
        raise ValueError("请输入相机密码，或设置 CAMERA_PASSWORD 环境变量")

    return (
        f"rtsp://{quote(user, safe='')}:{quote(password, safe='')}"
        f"@{ip}:{port}/Streaming/Channels/{channel}"
    )


@app.get("/")
def index():
    return send_from_directory(str(WEB_DIR), "index.html")


@app.get("/api/config")
def api_config():
    return jsonify(
        {
            "models": list_models(),
            "devices": AVAILABLE_DEVICES,
            "has_env_password": bool(os.environ.get("CAMERA_PASSWORD")),
            "default_model": SETTINGS["model"],
            "default_device": SETTINGS["device"],
            "default_conf": SETTINGS["conf"],
            "default_cameras": [
                {
                    "id": "cam1",
                    "name": "机位 1",
                    "ip": os.getenv("BRSOP_CAM1_IP", ""),
                    "port": 554,
                    "user": os.getenv("BRSOP_CAMERA_USER", ""),
                    "channel": "102",
                    "enabled": True,
                },
                {
                    "id": "cam2",
                    "name": "机位 2",
                    "ip": os.getenv("BRSOP_CAM2_IP", ""),
                    "port": 554,
                    "user": os.getenv("BRSOP_CAMERA_USER", ""),
                    "channel": "102",
                    "enabled": True,
                },
            ],
        }
    )


@app.get("/api/status")
def api_status():
    cameras = manager.snapshot()
    states = list(cameras.values())

    def any_phase(phase):
        return any(cam.get("phase") == phase for cam in states)

    if not states:
        phase = "idle"
    elif any_phase("running"):
        phase = "running"
    elif any_phase("connecting"):
        phase = "connecting"
    elif any_phase("error"):
        phase = "error"
    else:
        phase = "idle"

    errors = [cam.get("error", "") for cam in states if cam.get("error")]
    primary = cameras.get("cam1") or (states[0] if states else {})
    data = {
        "phase": phase,
        "error": "；".join(errors),
        "cameras": cameras,
        "model": primary.get("model", manager.model),
        "device": primary.get("device", manager.device),
        "conf": manager.conf,
        "has_env_password": bool(os.environ.get("CAMERA_PASSWORD")),
    }
    # 兼容旧版单机位字段
    for key in (
        "size",
        "resolution",
        "camera_fps",
        "processed_fps",
        "infer_ms",
        "detections",
        "frames",
        "last_frame_ms",
    ):
        data[key] = primary.get(key)
    return jsonify(data)


@app.post("/api/start")
def api_start():
    payload = request.get_json(silent=True) or {}
    try:
        model_name = str(payload.get("model") or SETTINGS["model"])
        if Path(model_name).name != model_name or not model_name.lower().endswith(".onnx"):
            raise ValueError("模型名不合法")
        model_path = ROOT / model_name
        if not model_path.exists():
            raise ValueError(f"模型不存在: {model_name}")

        device = str(payload.get("device") or SETTINGS["device"]).upper()
        conf = float(payload.get("conf", SETTINGS["conf"]))
        conf = min(max(conf, 0.01), 0.99)
        size = int(payload.get("size") or SETTINGS["size"])

        raw_cameras = payload.get("cameras")
        if raw_cameras is None:
            # 兼容旧版单机位请求
            raw_cameras = [
                {
                    "id": "cam1",
                    "name": "机位 1",
                    "source": payload.get("source"),
                    "ip": payload.get("ip"),
                    "port": payload.get("port"),
                    "user": payload.get("user"),
                    "password": payload.get("password"),
                    "channel": payload.get("channel"),
                }
            ]
        if not isinstance(raw_cameras, list) or not raw_cameras:
            raise ValueError("至少启用一个机位")
        if len(raw_cameras) > 2:
            raise ValueError("当前最多支持 2 个机位")

        configs = []
        seen = set()
        for index, cam in enumerate(raw_cameras):
            if not isinstance(cam, dict):
                raise ValueError("机位配置格式不正确")
            cam_id = str(cam.get("id") or f"cam{index + 1}")
            if cam_id not in ("cam1", "cam2"):
                raise ValueError("机位 ID 只能是 cam1 或 cam2")
            if cam_id in seen:
                raise ValueError(f"机位 ID 重复: {cam_id}")
            seen.add(cam_id)
            source = build_source(cam)
            configs.append(
                {
                    "id": cam_id,
                    "name": str(cam.get("name") or f"机位 {index + 1}"),
                    "source": source,
                }
            )

        errors = manager.start(
            configs,
            model_path,
            device,
            conf,
            0.45,
            SETTINGS["names"],
            fallback_size=size,
        )
        cameras = manager.snapshot()
        if errors and len(errors) == len(configs):
            return (
                jsonify(
                    {
                        "ok": False,
                        "error": "；".join(errors.values()),
                        "cameras": cameras,
                    }
                ),
                400,
            )
        return jsonify({"ok": True, "cameras": cameras, "errors": errors})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.post("/api/stop")
def api_stop():
    manager.stop()
    return jsonify({"ok": True, "cameras": manager.snapshot()})


@app.post("/api/settings")
def api_settings():
    payload = request.get_json(silent=True) or {}
    try:
        conf = float(payload.get("conf", manager.conf))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "置信度必须是数字"}), 400
    conf = min(max(conf, 0.01), 0.99)
    manager.set_conf(conf)
    SETTINGS["conf"] = conf
    return jsonify({"ok": True, "conf": conf})


def mjpeg_generator(broker: FrameBroker):
    last_seq = -1
    while True:
        item = broker.wait_next(last_seq)
        if item is None:
            continue
        last_seq, jpeg = item
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n"
            b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n"
            + jpeg
            + b"\r\n"
        )


@app.get("/video_feed/<cam_id>")
def video_feed(cam_id):
    runtime = manager.get(cam_id)
    if runtime is None:
        return jsonify({"error": "机位不存在或未启动"}), 404
    response = Response(
        mjpeg_generator(runtime.broker),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["X-Accel-Buffering"] = "no"
    return response


@app.get("/snapshot/<cam_id>")
def snapshot(cam_id):
    runtime = manager.get(cam_id)
    if runtime is None:
        return jsonify({"error": "机位不存在或未启动"}), 404
    jpeg = runtime.broker.get()
    if jpeg is None:
        return jsonify({"error": "暂无画面"}), 404
    return Response(
        jpeg,
        mimetype="image/jpeg",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOX 实时检测 Web 前端")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址，局域网访问用 0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--source", default="", help="测试用：RTSP 地址或视频文件，设置后自动启动")
    parser.add_argument("--model", default="yolox_s.onnx")
    parser.add_argument("--size", type=int, default=640, help="动态输入模型的重塑尺寸")
    parser.add_argument("--device", default=DEFAULT_DEVICE, choices=["GPU", "CPU", "AUTO"])
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--names", default="coco80", help="coco80、逗号分隔类名或 data.yaml")
    parser.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    return parser.parse_args()


def main():
    args = parse_args()
    SETTINGS.update(
        model=args.model,
        device=args.device.upper(),
        conf=args.conf,
        size=args.size,
        names=load_names(args.names),
    )

    if args.open:
        def open_browser():
            time.sleep(1.2)
            webbrowser.open(f"http://127.0.0.1:{args.port}")

        threading.Thread(target=open_browser, daemon=True).start()

    if args.source:
        try:
            errors = manager.start(
                [{"id": "cam1", "name": "机位 1", "source": args.source}],
                ROOT / args.model,
                args.device,
                args.conf,
                0.45,
                SETTINGS["names"],
                fallback_size=args.size,
            )
            if errors:
                print(f"[web] 自动启动失败: {errors}", flush=True)
        except Exception as exc:
            print(f"[web] 自动启动失败: {exc}", flush=True)

    print(f"[web] 打开 http://127.0.0.1:{args.port} （监听 {args.host}）", flush=True)
    try:
        app.run(
            host=args.host,
            port=args.port,
            threaded=True,
            use_reloader=False,
        )
    finally:
        manager.stop()


if __name__ == "__main__":
    main()
