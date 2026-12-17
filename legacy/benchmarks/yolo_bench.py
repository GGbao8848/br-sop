"""YOLO 可运行性 / 性能快速验证脚本（Windows，CPU / Intel GPU / DirectML）。

用法:
    python legacy/benchmarks/yolo_bench.py                 # 推理基准（自动尝试 CPU、OpenVINO GPU）
    python legacy/benchmarks/yolo_bench.py --train-test    # 额外跑 coco128 1 epoch，估算训练速度

说明:
    - 首次运行会下载 yolo11n.pt（约 5.4MB）和 coco128（训练测试用，约 7MB）。
    - OpenVINO GPU 仅在 Intel GPU 上可用；脚本会自动检测，失败则跳过。
    - DirectML 需要先安装 onnxruntime-directml（可选）。
"""
import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = "yolo11n.pt"
IMGSZ = 640
WARMUP = 5
ITERS = 30


def human_hw():
    info = {
        "os": platform.platform(),
        "cpu": platform.processor(),
        "python": platform.python_version(),
        "threads": os.cpu_count(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_xpu"] = getattr(torch, "xpu", None) is not None and torch.xpu.is_available()
        info["torch_cuda"] = torch.cuda.is_available()
    except Exception as e:  # noqa: BLE001
        info["torch_error"] = str(e)
    try:
        import openvino as ov

        info["openvino"] = ov.__version__
        core = ov.Core()
        info["ov_devices"] = core.available_devices
        if "GPU" in core.available_devices:
            info["ov_gpu_name"] = core.get_property("GPU", "FULL_DEVICE_NAME")
    except Exception as e:  # noqa: BLE001
        info["openvino_error"] = str(e)
    return info


def make_image(h=720, w=1280):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (32, 32, 32)
    img[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = (180, 120, 60)
    return img


def bench_predict(model, img, device, label, iters=ITERS):
    """端到端 predict（含前处理 + 推理 + NMS），返回 FPS 与单帧延迟。"""
    for _ in range(WARMUP):
        model.predict(img, imgsz=IMGSZ, device=device, verbose=False, conf=0.25)
    t0 = time.perf_counter()
    for _ in range(iters):
        model.predict(img, imgsz=IMGSZ, device=device, verbose=False, conf=0.25)
    dt = (time.perf_counter() - t0) / iters
    return {"engine": label, "fps": round(1 / dt, 1), "latency_ms": round(dt * 1000, 1)}


def bench_torch_cpu(img):
    from ultralytics import YOLO

    model = YOLO(MODEL)
    return bench_predict(model, img, "cpu", "PyTorch CPU")


def bench_openvino(img):
    """OpenVINO：端到端 CPU + 原生纯推理 CPU/GPU（GPU 需 Intel 显卡驱动）。"""
    from ultralytics import YOLO
    import openvino as ov

    results = []
    model = YOLO(MODEL)
    exported = model.export(format="openvino", imgsz=IMGSZ)
    ov_model = YOLO(str(exported))
    try:
        results.append(bench_predict(ov_model, img, "cpu", "OpenVINO CPU 端到端"))
    except Exception as e:  # noqa: BLE001
        print(f"  [skip] OpenVINO CPU 端到端: {type(e).__name__}: {e}")

    core = ov.Core()
    ir = Path(exported) / f"{Path(MODEL).stem}.xml"
    try:
        m = core.read_model(str(ir))
    except Exception as e:  # noqa: BLE001
        print(f"  [skip] OpenVINO 原生: {e}")
        return results
    x = np.random.rand(1, 3, IMGSZ, IMGSZ).astype(np.float32)
    for dev in ("CPU", "GPU"):
        if dev != "CPU" and dev not in core.available_devices:
            continue
        try:
            cm = core.compile_model(m, dev)
            for _ in range(5):
                cm([x])
            t0 = time.perf_counter()
            for _ in range(50):
                cm([x])
            dt = (time.perf_counter() - t0) / 50
            results.append(
                {"engine": f"OpenVINO {dev} 纯推理", "fps": round(1 / dt, 1), "latency_ms": round(dt * 1000, 1)}
            )
        except Exception as e:  # noqa: BLE001
            print(f"  [skip] OpenVINO {dev} 纯推理: {type(e).__name__}: {str(e)[:160]}")
    return results


def bench_directml(img):
    """ONNX Runtime DirectML（Intel/AMD 核显通用，需 onnxruntime-directml）。"""
    try:
        import onnxruntime as ort
    except ImportError:
        return []
    if "DmlExecutionProvider" not in ort.get_available_providers():
        return []
    from ultralytics import YOLO

    model = YOLO(MODEL)
    onnx_path = model.export(format="onnx", imgsz=IMGSZ, simplify=True, dynamic=False)
    sess = ort.InferenceSession(str(onnx_path), providers=["DmlExecutionProvider"])
    name = sess.get_inputs()[0].name
    x = np.random.rand(1, 3, IMGSZ, IMGSZ).astype(np.float32)
    for _ in range(2):
        sess.run(None, {name: x})
    t0 = time.perf_counter()
    for _ in range(ITERS):
        sess.run(None, {name: x})
    dt = (time.perf_counter() - t0) / ITERS
    return [{"engine": "ONNX DirectML (纯推理)", "fps": round(1 / dt, 1), "latency_ms": round(dt * 1000, 1)}]


def train_test(device="cpu"):
    from ultralytics import YOLO

    print(f"\n[训练测试] coco128, 1 epoch, imgsz=640, batch=8, device={device} ...")
    model = YOLO(MODEL)
    t0 = time.perf_counter()
    model.train(
        data="coco128.yaml",
        epochs=1,
        imgsz=IMGSZ,
        batch=8,
        device=device,
        workers=0,
        plots=False,
        val=False,
        verbose=False,
        project=str(ROOT / "runs"),
        name="train_test",
        exist_ok=True,
    )
    total = time.perf_counter() - t0
    # coco128: 126 张训练图，batch=8 -> 每 epoch 约 16 个 iter
    n_train = 126
    iters = int(np.ceil(n_train / 8))
    return {
        "dataset": "coco128 (126 imgs)",
        "epoch_time_s": round(total, 1),
        "iters_per_epoch": iters,
        "sec_per_iter": round(total / iters, 2),
        "est_min_per_epoch_1000imgs": round(total / iters * (1000 / 8) / 60, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-test", action="store_true")
    ap.add_argument(
        "--train-device",
        default="auto",
        choices=["auto", "cpu", "xpu"],
        help="训练设备：auto=有 Intel XPU 就用 XPU，否则 CPU",
    )
    args = ap.parse_args()

    os.chdir(ROOT)
    info = human_hw()
    print("=" * 60)
    print("硬件 / 运行环境")
    print(json.dumps(info, indent=2, ensure_ascii=False))

    img = make_image()
    results = []
    for fn in (bench_torch_cpu, bench_openvino, bench_directml):
        try:
            r = fn(img)
            results += r if isinstance(r, list) else [r]
        except Exception as e:  # noqa: BLE001
            print(f"[失败] {fn.__name__}: {type(e).__name__}: {e}")

    print("\n" + "=" * 60)
    print("推理结果（1280x720 -> 640, batch=1, 端到端）")
    for r in results:
        print(f"  {r['engine']:<28} {r['fps']:>7.1f} FPS   {r['latency_ms']:>6.1f} ms")

    summary = {"hardware": info, "inference": results}
    if args.train_test:
        dev = args.train_device
        if dev == "auto":
            try:
                import torch

                dev = "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"
            except Exception:  # noqa: BLE001
                dev = "cpu"
        try:
            tr = train_test(dev)
            print("\n[训练结果]")
            print(json.dumps(tr, indent=2, ensure_ascii=False))
            summary["train"] = tr
        except Exception as e:  # noqa: BLE001
            print(f"[训练失败] {type(e).__name__}: {e}")
            summary["train_error"] = str(e)

    out = ROOT / "bench_result.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n结果已保存: {out}")


if __name__ == "__main__":
    main()
