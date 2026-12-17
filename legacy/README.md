# 旧入口与目录迁移

这里保留以前的工具；现场按序检测用[根目录的启动脚本](../run_lamp_demo.bat)，不使用这些入口。

除非归档文档明确在重跑历史分支，命令从仓库根目录执行。旧 BAT 本身会切回根目录，直接双击也可。原虚拟环境、模型文件、数据集、录像及基准输出的位置保持原样。已有快捷方式或外部脚本使用下列旧路径的，需要更新目标路径。

| 原来在根目录 | 新位置 |
| --- | --- |
| `run_field.bat` | [`legacy/field/run_field.bat`](field/run_field.bat)，原双几何配准、无顺序入口 |
| `run_web.bat`、`web_detect.py`、`web/` | [`legacy/web/`](web)，静态页面在 `legacy/web/static/` |
| `run_bench.bat`、`run_yolox_bench.bat`、`setup_arc.bat`、`yolo_bench.py` | [`legacy/benchmarks/`](benchmarks)；其中 YOLO11/Ultralytics 只供早期对比，不计入部署依赖 |
| `setup_yolox.bat` | [`legacy/setup_yolox.bat`](setup_yolox.bat)，旧 Web/通用基准的安装程序，不是当前离线工位安装入口 |
| `yolo2coco.py`、`train_yolox_cpu.py`、`export_yolox_onnx.py` | [`legacy/training/`](training)，训练电脑使用 |
| `yolox_bench.py`、`yolox_rtsp.py` | [`tools/`](../tools)，检测预处理、解码、NMS 也是桌面程序的运行依赖，不能当作旧文件删除 |
| `一键配置远程管理.bat` | [`deploy/ssh/`](../deploy/ssh)，与被调用的 `install.ps1` 同目录 |
| `BR-SOP-现场操作.md`、`README_交付方案.md`、原 README 及历史记录 | [`docs/archive/`](../docs/archive) |

## 常用旧命令

```powershell
.\legacy\field\run_field.bat
.\legacy\web\run_web.bat
.\legacy\benchmarks\run_yolox_bench.bat
python tools/yolox_bench.py --help
python tools/yolox_rtsp.py --help
python legacy/training/yolo2coco.py --help
```

旧 Web 前端未启用登录认证，默认监听本机，只用作本机或经批准的隔离调试。训练/导出依然需要单独的依赖、标注和权重；用 `git submodule update --init -- third_party/YOLOX` 准备锁定的子模块，可在有网时准备后按规定离线传输。历史 `tools/finetune_side_1214.py` 仍要求当时 GPU 工程里的 CUDA 适配版训练器，优先使用从当时工作目录提供的 `train_yolox_cpu.py`；这里归档的 CPU 版不替代它。
