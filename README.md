# BR-SOP · Windows 工位检测部署

当前入口是仓库根目录的 [`run_lamp_demo.bat`](run_lamp_demo.bat)。它使用俯视相机定位工件和螺柱，侧视相机只看红灯，程序支持按序检测和无序检测，开班前在顶部选择，默认按序记点并保存每轮复核材料。不判断扭矩，不向产线发送放行指令。

[运行监控、班次数据库与异常恢复](docs/station-architecture.md) · [遮挡设置和空台学习](docs/top-scene.md)

## 开班前

1. **先保留原部署。** 在独立目录准备候选分支；新目录验证通过前，不覆盖正在运行的工位目录。同一工位不要同时开启两个取流实例。
2. **准备本机运行环境。** 启动脚本优先使用根目录 `.venv-station\Scripts\python.exe`（OpenVINO GPU）；没有它时使用 `.venv-yolox\Scripts\python.exe`（CPU）。如果选中的环境缺依赖或 GPU 不可用，先核对驱动和环境，不会自动切到另一套。新装准备带 Tk 的 CPython 3.11 x64，按 [固定依赖版本](tools/requirements-station.txt) 安装。无外网工位用内部批准的离线 wheels，例如在新测试目录创建 CPU 环境：

   ```powershell
   py -3.11 -m venv .venv-yolox
   .\.venv-yolox\Scripts\python.exe -m pip install --no-index --find-links "<本机离线 wheel 目录>" -r tools\requirements-station.txt
   ```

3. **补齐本机资产。** 复制已验证的站点标定到 `datasets/sop_1214/calibration/`。把一个与本站导出格式兼容的俯视工具模型放入 [`models/tool_detection/`](models/tool_detection/README.md)，文件名可自定，必须只有一个 `.onnx`。不用复制侧视模型到此目录。启用左侧点位图还需要标定目录里的 `production.png` 和 `production.json`。
4. **启动与复核。** 双击根目录 `run_lamp_demo.bat`，核对就绪提示里的模型及 CPU/GPU；在界面填写本机相机接入参数（默认 102 子码流），点击「开始」。顺序、跳号、换件、回放见 [班次操作与验收](docs/lamp-demo.md)。结果仍写入本机 `runs/field/`。

仓库只包含程序，不包含现场模型权重、标定资产、相机账号密码或录像。请通过已批准的内部渠道传送本机资产；不要提交到 Git。

## 目录

| 路径 | 主要用途 |
| --- | --- |
| `run_lamp_demo.bat` | 当前工位唯一根目录启动入口 |
| `tools/` | 桌面程序、双路录像、复核、推理依赖及本地验证脚本 |
| `models/tool_detection/` | 按站部署的俯视检测模型目录，权重不入库 |
| `deploy/` | 单独的运维维护工具；日常复核和开班不需要运行 |
| `docs/` | 当前操作说明及历史文档 |
| `legacy/` | 旧桌面入口、Web、通用基准、训练与导出工具 |
| `third_party/YOLOX` | 保留原地址、路径和 Git 锁定版本；当前桌面入口不需要初始化 |

`datasets/`、`runs/`、原有虚拟环境仍放在原位置，不需要随此次整理移动。旧入口和迁移对照见 [legacy/README.md](legacy/README.md)，以前的验证和交付记录见 [归档索引](docs/archive/README.md)。
