# 推理机配置与实测报告（Intel Arc 130T）

> 历史资料，不是当前部署步骤。现用入口见 [部署说明](../../README.md)。

> 日期：2026-12-02  
> 仓库基线：`964e747`（main）  
> 定位：br-sop 推理机；训练在 NVIDIA 机器进行，本机不承担训练任务。

## 1. 硬件与系统

| 项目 | 配置 |
|---|---|
| CPU | Intel Core Ultra 5 225H，14 核 14 线程 |
| GPU | Intel Arc 130T 核显，8 GB 共享显存，驱动 32.0.101.9033 |
| 独立显卡 | 无 NVIDIA / AMD 独显 |
| 内存 | 16 GB（15.5 GiB） |
| 硬盘 | C: 总 953 GB，测试时可用 893 GB |
| 系统 | Windows 11 IoT 企业版 23H2，Build 22631，x64 |

## 2. 软件环境

| 组件 | 版本 |
|---|---|
| Python | 3.11.18（uv 管理） |
| OpenVINO | 2026.5.0 |
| OpenCV | 5.1.0.95 |
| NumPy | 2.4.6 |
| PyYAML | 6.0.4 |
| 虚拟环境 | `.venv-yolox`（`legacy/setup_yolox.bat` 创建） |

OpenVINO 设备探测结果：

```text
devices: ['CPU', 'GPU']
GPU: Intel(R) Arc(TM) 130T GPU (8GB) (iGPU)
CPU: Intel(R) Core(TM) Ultra 5 225H
```

### 2.1 环境问题记录：缺少 MSVC 运行库

本机 Windows 未安装 VC++ 运行库（System32 下 `msvcp140.dll`、`vcruntime140.dll`、`vcruntime140_1.dll`、`concrt140.dll` 均缺失），首次 `import openvino` 报：

```text
ImportError: DLL load failed while importing _pyopenvino: 找不到指定的模块。
```

原因：`_pyopenvino.pyd` 和 `openvino.dll` 依赖 `MSVCP140.dll`；uv 的 venv `python.exe` 只是转发器，实际进程镜像位于 `sys.base_prefix`，把 DLL 放到 venv 的 `Scripts\` 不生效。

本机临时修复：从 `numpy.libs\msvcp140-*.dll` 复制为 `msvcp140.dll`，放到：

```text
C:\Users\Admin\AppData\Roaming\uv\python\cpython-3.11.18-windows-x86_64-none
```

正式交付建议在目标机安装 **Microsoft Visual C++ 2015–2022 Redistributable**，不要依赖该复制操作。若 uv 升级 Python 版本后问题复发，需重新处理。

## 3. 测试方法

- 模型：YOLOX 官方 ONNX（Apache-2.0，release 0.1.1rc0）
  - `yolox_s.onnx`，输入 640×640
  - `yolox_tiny.onnx`，输入 416×416
- 静态图基准：`bus.jpg`（1080×810），预热 5 次、统计 50 次；纯推理只计编译模型调用，端到端包含 letterbox 预处理、推理、decode、NMS（不含画框/编码）。
- 视频基准：1080p 30 FPS MP4（mp4v 编码，300 帧），预热 10 帧、统计 150 帧；包含视频解码、预处理、推理、decode/NMS、画框，不含显示和推流编码。
- 测试命令：

```bat
legacy\benchmarks\run_yolox_bench.bat
```

## 4. 静态图基准结果

| 模型 | 输入 | 设备 | 纯推理 | 纯推理 FPS | 端到端 | 端到端 FPS | 检出 |
|---|---|---:|---|---:|---|---:|---:|
| YOLOX-S | 640 | CPU | 39.5 ms | 25.3 | 44.3 ms | 22.6 | 5 |
| YOLOX-S | 640 | **Arc GPU** | **5.9 ms** | **168.3** | **10.2 ms** | **97.9** | 5 |
| YOLOX-Tiny | 416 | CPU | 16.1 ms | 62.3 | 18.3 ms | 54.6 | 4 |
| YOLOX-Tiny | 416 | **Arc GPU** | **2.9 ms** | **344.9** | **5.3 ms** | **188.4** | 4 |

GPU 相对 CPU 的纯推理加速：YOLOX-S 约 **6.7×**，YOLOX-Tiny 约 **5.5×**；CPU/GPU 检出结果一致。

## 5. 1080p 视频循环实测

单路 1080p 视频，完整循环（解码 → 预处理 → 推理 → NMS → 画框）：

| 模型 | 设备 | 解码 | 预处理 | 推理 | 后处理+画框 | 单帧总计 | 实测 FPS |
|---|---|---:|---:|---:|---:|---:|---:|
| 仅解码基线 | — | 4.1 ms | — | — | — | 4.1 ms | 241.9 |
| YOLOX-S 640 | **Arc GPU** | 4.4 ms | 2.2 ms | 7.0 ms | 4.0 ms | **17.5 ms** | **57.2** |
| YOLOX-S 640 | CPU | 4.4 ms | 2.1 ms | 42.7 ms | 4.6 ms | 53.8 ms | 18.6 |
| YOLOX-Tiny 416 | **Arc GPU** | 4.1 ms | 1.0 ms | 3.5 ms | 3.0 ms | **11.6 ms** | **86.5** |
| YOLOX-Tiny 416 | CPU | 4.1 ms | 1.1 ms | 15.6 ms | 3.4 ms | 24.2 ms | 41.4 |

结论：

- **单路 1080p 25/30 FPS 实时可满足**：GPU 上 YOLOX-S 约 57 FPS（30 FPS 的 1.9×），Tiny 约 86 FPS（2.9×）。
- **纯 CPU 跑 YOLOX-S 不够实时**：1080p 循环 18.6 FPS；Tiny 416 的 41.4 FPS 可以。
- **多路需要异步流水线**：当前为同步单路循环；多路建议每路独立解码线程 + `AsyncInferQueue`，按吞吐估算 GPU 上 S 640 可稳跑 1 路 30 FPS、2 路偏紧；Tiny 416 可覆盖 2 路 30 FPS 较稳。
- Arc 130T 为核显，与显示共享内存/算力；接显示器、后台 GPU 应用、电池供电时性能会下降。
- 以上为 1080p 软件解码；4K、RTSP 网络抖动和推流编码会额外增加开销。

## 6. 模型训练建议（在 NVIDIA 机器执行）

训练、导出 ONNX、OpenVINO 推理三处输入尺寸必须一致，且尺寸为 **32 的倍数**（YOLOX 最大 stride 32）。

| 场景 | 推荐模型 | 训练/推理尺寸 | 依据 |
|---|---|---|---|
| 默认：单路 1080p 实时 | **YOLOX-S** | **640×640** | 本机 GPU 实测 57 FPS |
| 多路 / 低功耗 | **YOLOX-Tiny** | **416×416**（或 480/512 折中） | 本机 GPU 实测 86 FPS |
| 远距离 / 小目标 | YOLOX-S | 736 或 800 | 需在目标数据上复测速度与精度 |
| 近景 / 大目标 | YOLOX-Tiny | 416 | 精度足够时优先速度 |

其他建议：

1. 数据保留原始 1080p，不要预先缩到 640；letterbox 和增强由 YOLOX 训练流程处理。
2. 从 COCO 预训练权重微调（`yolox_s.pth` / `yolox_tiny.pth`）；类别数不同时 head 会自动跳过不匹配部分。
3. 小数据集建议 100–150 epochs，大数据集 300 epochs；最后约 15 epochs 关闭 mosaic（官方 trainer 的 `no_aug`）。
4. NVIDIA 训练 batch 建议从 16 起步（S 640），按显存调整；Tiny 416 可用更大 batch。
5. 小目标在 640 下仍漏检时，优先提高采集分辨率、裁剪 ROI 或切图推理，不要盲目上 1024。
6. 本机 CPU 训练仅作兜底/验证：Tiny 416 约 2.5–3.5 小时/63 epochs，S 640 约 10–13 小时/63 epochs（16 GB 内存下 batch 建议 4–8）。

## 7. 复现与后续

```bat
legacy\setup_yolox.bat
legacy\benchmarks\run_yolox_bench.bat
```

自定义模型验证：

```bat
.venv-yolox\Scripts\python.exe tools/yolox_bench.py --model your_model.onnx --size 640 --names person,helmet,vest
```

后续在 NVIDIA 机器训练完成后，将同一尺寸的 ONNX 拷贝到本机，用上述命令复测 GPU FPS；若需要多路实时，建议补充 `AsyncInferQueue` 视频推理脚本。
