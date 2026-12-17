# YOLO + SOP 交付方案：Apache-2.0 路线验证报告

> 历史资料，不是当前部署步骤。现用入口见 [部署说明](../../README.md)。

> 结论：**推理和训练都验证通过**。用 YOLOX（Apache-2.0）替代 Ultralytics YOLO11（AGPL-3.0），
> 训练 → 导出 ONNX → OpenVINO 推理整条链路可在无 NVIDIA 的机器上跑通，交付客户无 AGPL 源码开放义务。

## 0. 先说明测试机器

本次实测机器是 **AMD Ryzen 7 8845H + Radeon 780M（32GB RAM）**，不是你说的 Ultra 5 225H + Arc 130T。
两者都是核显级别，CPU 性能接近，但 **OpenVINO 在 Intel Arc 上的 GPU 加速远好于 AMD 核显**。
所以下表的 CPU 数字可直接参考，GPU 数字请以 Arc 机器实测为准（脚本已准备好）。

## 1. 推理实测（1280×720 输入，batch=1，端到端含前后处理）

| 模型 | 输入 | 设备 | 纯推理 | 端到端 |
|---|---|---|---|---|
| **YOLOX-S** | 640 | CPU | 40.6 ms / 24.6 FPS | 49.1 ms / **20.4 FPS** |
| **YOLOX-Tiny** | 416 | CPU | 12.6 ms / 79.3 FPS | 15.2 ms / **65.8 FPS** |
| YOLOX-Tiny（自训练 checkpoint 导出后） | 416 | CPU | 12.2 ms / 82.3 FPS | 14.3 ms / **69.9 FPS** |
| YOLOX-S | 640 | GPU（AMD 780M） | 60.1 ms / 16.6 FPS | 81.6 ms / 12.3 FPS |
| YOLOX-Tiny | 416 | GPU（AMD 780M） | 25.5 ms / 39.2 FPS | 28.0 ms / 35.8 FPS |
| 参考：YOLO11n（AGPL，不可交付） | 640 | PyTorch CPU | — | 35–44 ms / 23–28 FPS |
| 参考：YOLO11n（AGPL，不可交付） | 640 | OpenVINO CPU | 17.7 ms / 56.6 FPS | — |

说明：
- 本机 OpenVINO 的 AMD GPU 后端未优化，GPU 反而比 CPU 慢；**Intel Arc 上 OpenVINO GPU 通常明显快于 CPU**，需实测。
- YOLOX-Tiny 416 在纯 CPU 上已有 **65+ FPS**，SOP 视频流（甚至 2–4 路）都够用。
- YOLOX-S 640 精度更高（COCO mAP 40.5 vs Tiny 32.8），CPU 约 20 FPS；Arc GPU 上预计更快。
- 检测结果与 YOLO11n 一致（bus 0.94 + 4 个 person），后处理已按官方 ONNX 格式实现。

## 2. 训练实测（CPU，无 NVIDIA）

| 模型 | 数据 | 输入/批大小 | 速度 | 1 epoch（128 图） |
|---|---|---|---|---|
| **YOLOX-Tiny** | coco128 | 416 / 8 | **1.33 s/iter** | 21.3 s |
| 参考：YOLO11n | coco128 | 640 / 8 | 1.7 s/iter | 53.9 s（含验证） |

按 500 张 SOP 图片、batch 8 估算：

| 模型 | iter/epoch | 每 epoch | 100 epochs |
|---|---|---|---|
| YOLOX-Tiny 416 | 63 | 约 1.5–2 分钟 | **约 2.5–3.5 小时** |
| YOLOX-S 640 | 63 | 约 6–8 分钟 | **约 10–13 小时** |

> 单 epoch 测试时 mosaic 增强被关闭，正式训练开启 mosaic 会略慢；以上为保守区间。
> 225H（14 核）与 8845H（8C/16T）CPU 训练速度同级别。

结论：**小数据集（几百张）本地 CPU 通宵可训完**；数据上千张或要反复调参，建议用云 GPU（AutoDL 等）跑官方 YOLOX，仍然 Apache-2.0。

## 3. 完整流水线

```
YOLO 格式数据
   │  legacy/training/yolo2coco.py
   ▼
COCO json（YOLOX 格式）
   │  legacy/training/train_yolox_cpu.py（本地 CPU）  或  官方 YOLOX tools/train.py（Linux/云 GPU）
   ▼
checkpoint (.pth)
   │  legacy/training/export_yolox_onnx.py（CPU 即可，不需要 NVIDIA）
   ▼
ONNX（20MB 左右）
   │  OpenVINO（Arc 上自动用 GPU）
   ▼
SOP 业务逻辑（检测结果 → 规则/状态机 → 告警/记录）
```

### 3.1 数据转换

YOLOX 要求目录结构：

```
datasets/my_sop/
├── annotations/
│   └── train.json
└── images/
    └── train2017/
        ├── 001.jpg
        └── ...
```

转换命令（从 Ultralytics `data.yaml`）：

```bash
python legacy/training/yolo2coco.py --data datasets/my_sop/data.yaml --split train \
    --out datasets/my_sop/annotations/train.json
```

### 3.2 本地 CPU 训练

```bash
# 首次安装（只需一次）
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install loguru tqdm thop ninja tabulate psutil tensorboard pycocotools onnx pyyaml opencv-python numpy
uv pip install --no-deps -e third_party/YOLOX

# 训练（示例：3 类，416，100 epochs）
python legacy/training/train_yolox_cpu.py --model tiny --classes 3 --size 416 --epochs 100 --batch 8 \
    --data-root datasets/my_sop --train-ann train.json \
    --ckpt yolox_tiny.pth --out runs
```

- `--ckpt yolox_tiny.pth` 建议加载 COCO 预训练权重（官方 release 下载），小数据集微调收敛快很多；类别数不同时 head 会自动跳过。
- `legacy/training/train_yolox_cpu.py` 是对官方 trainer 的最小 CPU 适配（官方硬编码 CUDA），适合本地验证和小数据训练。
- 生产训练建议 Linux/云 GPU + 官方 `tools/train.py`，不要依赖这层 patch。

### 3.3 导出 ONNX（CPU，无 NVIDIA）

```bash
python legacy/training/export_yolox_onnx.py -f third_party/YOLOX/exps/default/yolox_tiny.py \
    -c runs/yolox_cpu/latest_ckpt.pth -o yolox_tiny_sop.onnx --size 416
```

### 3.4 推理验证

```bash
python tools/yolox_bench.py --model yolox_tiny_sop.onnx --size 416 --names person,helmet,vest
```

### 3.5 有 NVIDIA 主机：训练 → 导出 → Intel 推理

完全可以，而且这是推荐架构：

```
NVIDIA 主机（CUDA）        交付中间格式           Intel / Arc 机器
训练 YOLOX        →        ONNX 文件        →    OpenVINO 推理
```

ONNX 与显卡无关；**不要**拷 `.engine` / TensorRT 引擎，那是 NVIDIA 专属的。
`.pth` 也能拷，但目标机还得装 PyTorch；直接给 ONNX 最干净。

#### 1) NVIDIA 主机环境

```bash
# CUDA 版 torch（按你的 CUDA 版本选 cu121/cu124/cu126）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
git clone --depth 1 https://github.com/Megvii-BaseDetection/YOLOX.git
cd YOLOX
pip install -r requirements.txt
pip install -v -e .          # Linux 会编译 fast_coco_eval，正常
```

#### 2) 数据布局（官方 trainer 默认）

```
datasets/my_sop/
├── annotations/
│   ├── train.json
│   └── val.json
├── train2017/*.jpg
└── val2017/*.jpg
```

用 `legacy/training/yolo2coco.py` 分别转换 train/val：

```bash
python legacy/training/yolo2coco.py --data datasets/my_sop/data.yaml --split train \
    --out datasets/my_sop/annotations/train.json
python legacy/training/yolo2coco.py --data datasets/my_sop/data.yaml --split val \
    --out datasets/my_sop/annotations/val.json
```

#### 3) 自定义 exp 文件

在 YOLOX 仓库新建 `exps/example/custom/yolox_s_sop.py`：

```python
from yolox.exp import Exp as MyExp

class Exp(MyExp):
    def __init__(self):
        super().__init__()
        self.depth = 0.33
        self.width = 0.50          # s；tiny 用 0.375
        self.exp_name = "yolox_s_sop"
        self.num_classes = 3       # 你的 SOP 类别数
        self.data_dir = "/path/to/datasets/my_sop"
        self.train_ann = "train.json"
        self.val_ann = "val.json"
        self.input_size = (640, 640)
        self.test_size = (640, 640)
        self.max_epoch = 100
        self.data_num_workers = 4
```

#### 4) 训练

```bash
python tools/train.py -f exps/example/custom/yolox_s_sop.py \
    -d 1 -b 16 --fp16 -o -c /path/to/yolox_s.pth
```

- `-c` 加载 COCO 预训练权重；类别数不同时 YOLOX 会跳过不匹配的 head。
- 500 张图、Tiny/S、100 epochs，单张 RTX 3060 级别通常几十分钟到 1–2 小时，比 CPU 快一个数量级。

#### 5) 导出 ONNX

**注意**：新版 PyTorch 已移除 `torch.onnx._export`，官方 `tools/export_onnx.py` 可能报
`AttributeError: module 'torch.onnx' has no attribute '_export'`。用本项目脚本即可（CPU 也能跑）：

```bash
python legacy/training/export_yolox_onnx.py -f YOLOX/exps/example/custom/yolox_s_sop.py \
    -c YOLOX_outputs/yolox_s_sop/best_ckpt.pth \
    -o yolox_s_sop.onnx --size 640
```

导出的是标准 ONNX（opset 11，输入 `1x3x640x640`，输出 `1x8400x(5+num_classes)`），
不含 CUDA 自定义算子，Arc 可以直接用。

#### 6) 拷到 Intel 机器推理

把 `yolox_s_sop.onnx` 拷过去：

```bash
python tools/yolox_bench.py --model yolox_s_sop.onnx --size 640 --names person,helmet,vest
```

脚本会自动测 OpenVINO CPU 和 GPU，输出 FPS 和检测结果。

#### 7) 可选：在 Intel 机器转 OpenVINO IR（FP16）

```python
import openvino as ov
m = ov.convert_model("yolox_s_sop.onnx")
ov.save_model(m, "yolox_s_sop.xml", compress_to_fp16=True)
```

IR 也是跨机器可用的，但对 OpenVINO 版本更敏感；**ONNX 作为交付中间格式最稳**，
到目标机再转 IR 即可。

#### 8) 一致性校验

- 同一张测试图分别在 NVIDIA（PyTorch/ONNX Runtime）和 Intel（OpenVINO）上跑，对比检测框和置信度；
- 用 val.json 在两边各跑一次 mAP，差异应在 1% 以内；
- 若差异大，先检查 letterbox 参数、RGB/BGR、是否做了归一化（YOLOX 是 RGB、0–255、不归一化）。

#### 9) 许可证

- YOLOX 训练/导出仍是 Apache-2.0，NVIDIA 只用于训练，不改变交付许可证；
- 交付物里不要放 TensorRT engine、CUDA 扩展或 NVIDIA 专有运行时；
- 交付的运行时依赖是 OpenVINO + OpenCV（Apache-2.0 / MIT），保留对应 LICENSE 即可。

## 4. 在 Arc 130T 机器上怎么跑

1. 把整个 `E:\sop` 目录拷到 Arc 机器（至少带上 `tools/yolox_bench.py`、`legacy/training/yolo2coco.py`、`bus.jpg`）。
2. 双击 `legacy/setup_yolox.bat`（建 Python 3.11 环境，只装 OpenVINO + OpenCV，不装 AGPL 的 ultralytics）。
3. 双击 `legacy/benchmarks/run_yolox_bench.bat`，会依次测 CPU 和 GPU。
4. 把输出（尤其是 `GPU` 行）发我，确认 Arc 的 OpenVINO GPU 是否被识别、FPS 多少。

预期：
- OpenVINO 会列出 `GPU`，设备名类似 `Intel(R) Arc(TM) 130T GPU`。
- YOLOX-Tiny 416 在 Arc 上应达到 CPU 的 1.5–3 倍（具体看驱动和功耗策略）。
- 如果 `GPU` 没出现：升级 Intel Arc 显卡驱动，并确认不是“节能/核显禁用”模式。

内存提醒：**如果“8GB”指的是整机内存**，推理没问题（模型 + OpenVINO 占用 <1GB），
但训练会很紧张（Windows 自身 + 数据 + 模型），建议 16GB 以上；如果 8GB 是显存/共享显存，推理充足。

## 5. 许可证合规

- YOLOX 代码与官方 COCO 权重均为 **Apache-2.0**，交付时保留 `third_party/YOLOX/LICENSE` 和版权声明即可，无需开源你的 SOP 应用。
- 不要把 `ultralytics` 包、YOLO11 权重、或由 ultralytics 训练/导出的模型放进交付物。
- 你的数据集、SOP 业务代码版权归你；建议在交付文档里列一份第三方组件清单（YOLOX、OpenVINO、OpenCV 等）。
- 以上不是法律意见，最终让公司法务确认。

## 6. 文件清单

| 文件 | 用途 |
|---|---|
| `tools/yolox_bench.py` | YOLOX OpenVINO 推理基准（CPU/GPU，支持自定义 ONNX） |
| `legacy/training/yolo2coco.py` | YOLO 格式 → YOLOX COCO json |
| `legacy/training/train_yolox_cpu.py` | 本地 CPU 训练（可配置模型/类别/尺寸/预训练权重） |
| `legacy/training/export_yolox_onnx.py` | checkpoint → ONNX（CPU 即可） |
| `legacy/setup_yolox.bat` / `legacy/benchmarks/run_yolox_bench.bat` | Arc 机器一键环境 + 基准 |
| `third_party/YOLOX/` | 官方 YOLOX 仓库（Apache-2.0） |
| `legacy/benchmarks/yolo_bench.py`、`legacy/benchmarks/setup_arc.bat` | 早期 YOLO11 PoC（AGPL），仅内部对比，**不要交付** |
| `runs/`、`datasets/coco128/` | 测试产物，可删除 |

## 7. 下一步

1. 在 Arc 机器跑 `legacy/setup_yolox.bat` + `legacy/benchmarks/run_yolox_bench.bat`，把 GPU 实测数字发我。
2. 给我 SOP 数据集的类别、图片数量、分辨率，以及是“检测物体”还是“判断步骤合规”，我帮你定 Tiny/S、输入尺寸和训练轮数。
3. 如果 SOP 需要判断“步骤顺序/动作是否合规”，YOLO 只负责检测，后面还要加一层规则/状态机（例如：检测到 A 后 5 秒内必须出现 B），这部分不涉及许可证问题。
