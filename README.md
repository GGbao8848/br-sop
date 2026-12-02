# br-sop — YOLO + SOP 视觉检测（Apache-2.0 路线）

基于 **YOLOX（Apache-2.0）** + **OpenVINO** 的 SOP 视觉检测方案，用于替代 Ultralytics YOLO11（AGPL-3.0），
可交付客户而不触发 AGPL 源码开放义务。

## 能力

- **训练**：YOLOX-Tiny / S，支持本地 CPU 训练，也支持 NVIDIA / 云 GPU 训练
- **导出**：checkpoint → ONNX（CPU 即可，无需 NVIDIA）
- **推理**：ONNX → OpenVINO，支持 Intel Arc GPU / CPU
- **数据**：Ultralytics YOLO 格式 → YOLOX COCO json
- **许可证**：YOLOX 代码与官方权重均为 Apache-2.0

## 快速开始

```bash
git clone --recursive https://github.com/GGbao8848/br-sop.git
cd br-sop
```

Windows（Intel Arc / CPU 推理）：

```bat
setup_yolox.bat        :: 安装 OpenVINO + OpenCV
run_yolox_bench.bat    :: 测 CPU / GPU 的 YOLOX FPS
```

自定义模型：

```bash
python yolox_bench.py --model your_model.onnx --size 640 --names person,helmet,vest
```

## 目录

| 文件 | 用途 |
|---|---|
| `yolox_bench.py` | YOLOX OpenVINO 推理基准（CPU/GPU，支持自定义 ONNX） |
| `yolo2coco.py` | YOLO 格式 → YOLOX COCO json |
| `train_yolox_cpu.py` | 本地 CPU 训练（可配置模型/类别/尺寸/预训练权重） |
| `export_yolox_onnx.py` | checkpoint → ONNX（CPU 即可） |
| `setup_yolox.bat` / `run_yolox_bench.bat` | Windows 一键环境与基准 |
| `third_party/YOLOX` | 官方 YOLOX 子模块（Apache-2.0） |

> `yolo_bench.py`、`setup_arc.bat`、`run_bench.bat` 是早期 YOLO11（AGPL）对比用 PoC，
> **不要放进交付物**。

## 文档

- [完整验证报告：训练/推理实测、NVIDIA 训练流程、交付与许可证说明](README_交付方案.md)
- [本推理机配置与实测报告（Intel Arc 130T，2026-12-02）](docs/inference-machine-report.md)

## 许可证

- 本项目代码：未附 LICENSE 文件，如需开源/授权请自行补充。
- `third_party/YOLOX`：Apache-2.0，保留其 LICENSE。
- 交付运行时依赖 OpenVINO / OpenCV（Apache-2.0 / MIT）。
- 不要将 Ultralytics 代码、YOLO11 权重或其训练/导出的模型放入交付物。
