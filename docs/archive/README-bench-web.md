# br-sop — YOLO + SOP 视觉检测（Apache-2.0 路线）

> 历史资料，不是当前部署步骤。现用入口见 [部署说明](../../README.md)。

基于 **YOLOX（Apache-2.0）** + **OpenVINO** 的 SOP 视觉检测方案，用于替代 Ultralytics YOLO11（AGPL-3.0），
可交付客户而不触发 AGPL 源码开放义务。

## 能力

- **训练**：YOLOX-Tiny / S，支持本地 CPU 训练，也支持 NVIDIA / 云 GPU 训练
- **导出**：checkpoint → ONNX（CPU 即可，无需 NVIDIA）
- **推理**：ONNX → OpenVINO，支持 Intel Arc GPU / CPU
- **实时视频**：海康 RTSP → YOLOX/OpenVINO → 浏览器实时检测页面
- **数据**：Ultralytics YOLO 格式 → YOLOX COCO json
- **许可证**：YOLOX 代码与官方权重均为 Apache-2.0

## 快速开始

```bash
git clone --branch refactor/deployment-layout --recurse-submodules https://github.com/GGbao8848/br-sop.git
cd br-sop
```

Windows（Intel Arc / CPU 推理）：

```bat
legacy\setup_yolox.bat        :: 安装 OpenVINO + OpenCV
legacy\benchmarks\run_yolox_bench.bat    :: 测 CPU / GPU 的 YOLOX FPS
```

自定义模型：

```bash
python tools/yolox_bench.py --model your_model.onnx --size 640 --names person,helmet,vest
```

## 实时视频前端

```bat
legacy\web\run_web.bat
```

浏览器打开 <http://127.0.0.1:8000>，填写相机 IP / 用户名 / 密码，选择 **102 子码流**，点“开始检测”。页面支持：

- YOLOX-S / Tiny 模型切换、GPU / CPU 切换、置信度实时调节
- 实时 MJPEG 画面、检测框、相机 FPS / 推理耗时 / 分辨率
- 检测结果列表与截图保存

相机建议使用子码流（H.264 / 720p / 25fps）。密码只保存在内存，不写入磁盘；也可用 `CAMERA_PASSWORD` 环境变量提供。

首次使用先运行 `legacy/benchmarks/run_yolox_bench.bat` 下载官方 ONNX，或把自定义模型放到仓库根目录。自定义类别：

```bat
legacy\web\run_web.bat --model your_model.onnx --names data.yaml
```

无相机时可用本地视频验证整条链路：

```bat
.venv-yolox\Scripts\python.exe legacy/web/web_detect.py --source test.mp4 --open
```

局域网其他设备访问：`legacy/web/run_web.bat --host 0.0.0.0`，然后打开 `http://<本机IP>:8000`。该服务未加登录认证，仅用于可信局域网调试。

## 目录

| 文件 | 用途 |
|---|---|
| `tools/yolox_bench.py` | YOLOX OpenVINO 推理基准（CPU/GPU，支持自定义 ONNX） |
| `tools/yolox_rtsp.py` | RTSP 命令行实时检测（海康/通用 RTSP） |
| `legacy/web/web_detect.py` | Web 实时检测后端（Flask + MJPEG + OpenVINO） |
| `legacy/web/static/` | Web 前端页面（HTML / CSS / JS，无构建） |
| `legacy/training/yolo2coco.py` | YOLO 格式 → YOLOX COCO json |
| `legacy/training/train_yolox_cpu.py` | 本地 CPU 训练（可配置模型/类别/尺寸/预训练权重） |
| `legacy/training/export_yolox_onnx.py` | checkpoint → ONNX（CPU 即可） |
| `legacy/setup_yolox.bat` / `legacy/benchmarks/run_yolox_bench.bat` / `legacy/web/run_web.bat` | Windows 一键环境、基准与实时 Web UI |
| `third_party/YOLOX` | 官方 YOLOX 子模块（Apache-2.0） |

> `legacy/benchmarks/yolo_bench.py`、`legacy/benchmarks/setup_arc.bat`、`legacy/benchmarks/run_bench.bat` 是早期 YOLO11（AGPL）对比用 PoC，
> **不要放进交付物**。

## 文档

- [完整验证报告：训练/推理实测、NVIDIA 训练流程、交付与许可证说明](README_交付方案.md)
- [本推理机配置与实测报告（Intel Arc 130T，2026-12-02）](inference-machine-report.md)
- [从相机接入到 YOLOX 实时检测：完整流程（海康 + OpenVINO，2026-12-09）](camera-rtsp-yolox-setup.md)
- [局域网访问与防火墙排查（同交换机 ping/网页超时）](lan-access-firewall.md)

## 许可证

- 本项目代码：未附 LICENSE 文件，如需开源/授权请自行补充。
- `third_party/YOLOX`：Apache-2.0，保留其 LICENSE。
- 交付运行时依赖 OpenVINO / OpenCV（Apache-2.0 / MIT）。
- 不要将 Ultralytics 代码、YOLO11 权重或其训练/导出的模型放入交付物。
