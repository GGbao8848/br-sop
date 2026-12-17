# 从相机接入到 YOLOX 实时检测：完整流程

> 历史资料，不是当前部署步骤。现用入口见 [部署说明](../../README.md)。

> 日期：2026-12-09  
> 适用：海康 DS-2CD2686FWDA2-IZS（固件 V5.7.23）+ Intel Arc 130T 推理机  
> 目标：新相机从零接入，到 RTSP 实时 YOLOX 检测跑通  
> 许可证路线：YOLOX（Apache-2.0）+ OpenVINO，交付物中不引入 Ultralytics / YOLO11（AGPL-3.0）

## 0. 流程总览

```
相机 ──网线──> PoE 交换机 ──网线──> 推理机网口
  1. 接线供电        2. 激活/登录        3. 配置子码流
  4. 验证 RTSP       5. 确认 OpenVINO    6. 跑 YOLOX 检测
```

推荐按顺序执行，每步都有可验证的结果，避免“黑屏/连不上”时来回猜。

| 步骤 | 产物 / 验证点 |
|---|---|
| 1. 接线供电 | 网口 Link Up，相机灯正常 |
| 2. 激活登录 | 浏览器能进相机 Web UI |
| 3. 配置子码流 | H.264 / 720p / 25fps / GOP 25 |
| 4. 验证 RTSP | VLC 能播 `.../Channels/102` |
| 5. 推理环境 | `available_devices` 包含 `GPU` |
| 6. 实时检测 | 带框画面 + 稳定 25 FPS |

## 1. 硬件连接与供电

| 项目 | 要求 |
|---|---|
| 供电 | PoE 802.3af/at 交换机，或 DC12V 电源；本机满载约 15W |
| 接线 | 相机接 PoE 口；推理机接交换机普通口即可（PoE 口接网卡也安全，会自动协商） |
| 网线 | Cat5e/Cat6，单段 ≤100m |
| 网段 | 相机与推理机在同一台交换机 / 同一 VLAN（SADP、ONVIF 依赖二层广播） |

检查链路（Windows）：

```powershell
Get-NetAdapter | Select-Object Name,Status,LinkSpeed
ipconfig
```

- 网口 `Up`、`1 Gbps` 说明物理链路正常；
- 如果拿到 `169.254.x.x`，说明交换机侧没有 DHCP，属于正常的独立调试网络，下一步手动配同网段 IP。

## 2. 相机激活与首次登录

### 2.1 默认地址

| 项目 | 默认值 |
|---|---|
| IP | `192.168.1.64` |
| 子网掩码 | `255.255.255.0` |
| HTTP / HTTPS | 80 / 443 |
| RTSP | 554 |
| SDK | 8000 |
| 用户名 | `admin` |
| 密码 | 新固件无默认密码，首次必须激活时设置 |

> 如果相机是二手的或改过 IP：用官方 **SADP** 搜索（同一广播域内有效，跨 VLAN 搜不到）。  
> 下载：<https://www.hikvision.com/en/support/tools/hitools/clc14d7e1a69a237dd/>

### 2.2 给推理机配同网段地址（临时）

相机默认 `192.168.1.64/24`，推理机需要 `192.168.1.x`。以管理员 PowerShell 执行：

```powershell
# 先查网口索引（示例：以太网 4 -> ifIndex 21）
Get-NetAdapter | Select-Object ifIndex,Name,Status

New-NetIPAddress -InterfaceIndex 21 -IPAddress 192.168.1.100 -PrefixLength 24
```

配置完成后如要恢复自动获取：

```powershell
Remove-NetIPAddress -InterfaceIndex 21 -IPAddress 192.168.1.100 -PrefixLength 24
```

> 注意：改 IP 需要管理员权限；同一网口不要同时保留会和公司网络冲突的静态地址。

### 2.3 浏览器激活

1. 打开 `https://192.168.1.64`（自签证书，点“继续访问”）；
2. 进入激活向导，设置 `admin` 密码：
   - 长度 8–16 位；
   - 至少包含大写、小写、数字、特殊字符中的 2 类；
3. 激活后登录，进入 **配置 → 网络 → 基本配置 → TCP/IP** 确认 IP / 网关。

**本机实测建议用 Edge**：Chrome 158 对“本地网络访问”有额外限制，网页预览会失败；Edge 正常。

### 2.4 确认设备信息（可选）

```bash
curl -k --digest -u admin:<相机密码> https://192.168.1.64/ISAPI/System/deviceInfo
```

本机实测返回：

```xml
<model>DS-2CD2686FWDA2-IZS</model>
<firmwareVersion>V5.7.23</firmwareVersion>
<macAddress>b0:ff:0d:bd:0c:98</macAddress>
```

## 3. 网页预览与解码插件

新版 Web UI（V5.x）在浏览器里看实时画面，依赖海康本地解码服务 **WebPlugins**（旧称 WebComponents）：

| 项目 | 值 |
|---|---|
| 安装包 | `WebPlugins.exe`，官方云地址 `https://hikdownload.ys7.com/web/webplugin/windows/webplugins/WebPlugins.exe` |
| 本机版本 | Web Plugins 4.0.2612.1 |
| 安装目录 | `C:\Program Files (x86)\Web Plugins\` |
| 本地服务 | `WebPluginService.exe`，监听 `127.0.0.1:34000` |
| 守护进程 | `WebPluginServiceWatchDog.exe` |

检查是否装好：

```powershell
Get-Process WebPluginService,WebPluginServiceWatchDog -ErrorAction SilentlyContinue
netstat -ano | findstr :34000
```

装好后**完全关闭浏览器再重开**，否则页面不会重新加载本地服务。

常见报错 **“预览失败，请更换浏览器、重装控件、检查网络或联系我司技术支持排查”**：

1. 本地服务没装 / 没启动：按上表检查进程和 34000 端口；
2. Chrome 限制：换 **Edge** 打开同一地址（本机验证有效）；
3. 插件装完没重启浏览器：全部关掉重开；
4. 仍失败：重装 `WebPlugins.exe`，再试 Edge。

> 网页预览只是调试用；给 YOLO 取流走 RTSP，不依赖网页插件。

## 4. 网络与 IP 规划

两种常见用法：

| 场景 | 做法 |
|---|---|
| 独立调试网络 | 相机 + 推理机都接 PoE 交换机，交换机不接公司网；推理机配 `192.168.1.100/24` |
| 接入公司网络 | 交换机上联公司路由器；相机改成公司网段空闲静态 IP + 网关，或开 DHCP |

注意：

- SADP / ONVIF 发现只在**同一广播域**有效，跨 VLAN 看不到；
- 相机改 IP 后，RTSP 地址、脚本参数要同步修改；
- 多台新相机默认都是 `192.168.1.64`，同时接入会冲突，需逐台激活改 IP。

## 5. 视频编码配置（给 YOLO）

路径：**配置 → 视音频 → 视频**，分别配置主码流和子码流。

### 5.1 子码流（实时检测用，102）

| 参数 | 建议值 | 说明 |
|---|---|---|
| 视频编码 | **H.264** | 兼容性最好，OpenCV/FFmpeg 解码稳定 |
| 分辨率 | **1280×720** | YOLO 输入 640，720p 足够 |
| 帧率 | 25 fps | 与检测节奏匹配 |
| 码率类型 | CBR | 比 VBR 稳定 |
| 码率上限 | 2048 Kbps | 720p25 足够 |
| I 帧间隔 / GOP | **25** | 首帧和重连更快 |
| SVC / 智能编码 | 关闭 | 避免兼容问题 |
| 音频 | 关闭 | 减少取流问题 |

### 5.2 主码流（录像用，101）

保持 4K + H.265 即可，不建议直接拿 4K 主码流做实时检测：解码开销大，YOLO 最终也会缩到 640。

### 5.3 用 ISAPI 核对配置

```bash
curl -k --digest -u admin:<相机密码> https://192.168.1.64/ISAPI/Streaming/channels/102
```

关键字段应为：

```xml
<videoCodecType>H.264</videoCodecType>
<videoResolutionWidth>1280</videoResolutionWidth>
<videoResolutionHeight>720</videoResolutionHeight>
<videoQualityControlType>CBR</videoQualityControlType>
<constantBitRate>2048</constantBitRate>
<GovLength>25</GovLength>
<SVC><enabled>false</enabled></SVC>
```

## 6. RTSP 取流

### 6.1 地址格式

```
rtsp://<用户名>:<密码>@<相机IP>:554/Streaming/Channels/101   # 主码流
rtsp://<用户名>:<密码>@<相机IP>:554/Streaming/Channels/102   # 子码流
```

密码含 `@ : / #` 等字符必须 URL 编码，例如 `br2026@it` → `br2026%40it`。脚本内部已用 `urllib.parse.quote` 处理。

先用 VLC 验证：

```
rtsp://admin:<密码>@192.168.1.64:554/Streaming/Channels/102
```

### 6.2 低延迟三要素（Python/OpenCV）

1. **RTSP 走 TCP**，避免 UDP 丢包花屏：

```python
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay",
)
```

2. **缓冲设为 1**：

```python
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
```

3. **独立线程持续 `read()`，只取最新帧**：否则 OpenCV/FFmpeg 内部缓冲会让画面越跑越延迟。参考 `tools/yolox_rtsp.py` 的实现。

## 7. 推理环境

### 7.1 复用现有环境（推荐）

`C:\project\br-sop\.venv-yolox`：

| 组件 | 版本 |
|---|---|
| Python | 3.11.18 |
| OpenVINO | 2026.5.0 |
| OpenCV | 5.1.0.95 |
| NumPy | 2.4.6 |
| PyYAML | 6.0.4 |

```powershell
C:\project\br-sop\.venv-yolox\Scripts\python.exe -c "import openvino as ov; c=ov.Core(); print(c.available_devices); print(c.get_property('GPU','FULL_DEVICE_NAME'))"
```

本机输出：

```
['CPU', 'GPU']
Intel(R) Arc(TM) 130T GPU (8GB) (iGPU)
```

### 7.2 重新创建环境

Windows 一键脚本：`legacy/setup_yolox.bat`。国内网络如果 GitHub 超时，可加镜像：

```powershell
$env:UV_PYTHON_INSTALL_MIRROR = "https://registry.npmmirror.com/-/binary/python-build-standalone"
$env:UV_DEFAULT_INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple"
uv venv --python 3.11 .venv-yolox
uv pip install --python .venv-yolox\Scripts\python.exe openvino numpy opencv-python pyyaml
```

> 不要走 Ultralytics/torch 路线：本机缺 VC++ 运行库，`import torch` 会报 `c10.dll` 加载失败；而且 YOLO11 是 AGPL-3.0，不适合放进交付物。

### 7.3 模型

| 模型 | 输入 | 用途 | 许可 |
|---|---|---|---|
| `yolox_s.onnx`（仓库已有） | 640×640 | 单路实时，精度优先 | Apache-2.0 |
| `yolox_tiny.onnx`（仓库已有） | 416×416 | 多路 / 低功耗 | Apache-2.0 |

均为 COCO 80 类预训练权重，可直接检测 person / car / chair / laptop / bottle 等常见目标。

## 8. 运行实时检测

代码：`tools/yolox_rtsp.py`（复用 `tools/yolox_bench.py` 的 `preprocess / decode / postprocess`）。

```powershell
set CAMERA_PASSWORD=<相机密码>
C:\project\br-sop\.venv-yolox\Scripts\python.exe C:\project\br-sop\tools\yolox_rtsp.py --bench-seconds 10
```

常用参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--channel` | `102` | 101 主码流 / 102 子码流 |
| `--model` | `yolox_s.onnx` | 可换 tiny 或自训练 ONNX |
| `--size` | `640` | 必须与模型输入一致（32 的倍数） |
| `--device` | 自动 | 有 GPU 用 GPU，否则 CPU |
| `--conf` | `0.30` | 置信度阈值 |
| `--bench-seconds` | `0` | >0 时循环检测并输出 FPS |
| `--names` | `coco80` | 自定义类别：类名列表或 `data.yaml` 路径 |

输出：

- `yolox_rtsp_demo.jpg`：单帧检测结果；
- `yolox_rtsp_demo_raw.jpg`：原始帧；
- `yolox_rtsp_bench.jpg`：循环检测的最后一帧。

### 8.1 本机实测（2026-12-09）

| 项目 | 结果 |
|---|---|
| 取流 | 1280×720 @ 25 fps，稳定 |
| 模型 / 设备 | YOLOX-S 640 / Arc 130T GPU |
| 单帧推理 | 首次 15.1 ms；热身后 **5.8 ms/帧（约 172 FPS）** |
| 实时循环 | 平均推理 6.4 ms，相机 25 FPS 下约 3 倍余量 |
| 检出示例 | person 0.90、person 0.58、laptop 0.31 |

> 测 FPS 注意：刚启动时缓冲帧会被快速排空，可能显示 50+ FPS 的虚高值；先连续读 3 秒再统计，才是相机的真实 25 FPS。

## 9. 常见问题排查

| 现象 | 可能原因 | 处理 |
|---|---|---|
| `192.168.1.64` 打不开 | 推理机不在同网段 / 网口没连 / 相机没供电 | 查 `Get-NetAdapter`、配 `192.168.1.100/24`、确认 PoE |
| 能找到设备但无法登录 | 相机未激活 / 密码错误 | 用 Edge 激活；SADP 重置密码 |
| 网页预览失败 | 缺 WebPlugins / Chrome 限制 / 未重启浏览器 | 装插件、用 Edge、完全重启浏览器 |
| RTSP 打开失败 | 密码特殊字符未编码 / 码流号错 / 编码不是 H.264 | URL 编码、用 102、改 H.264 |
| 画面花屏/卡顿 | UDP 丢包 / 码率过高 | `rtsp_transport;tcp`、降码率、用子码流 |
| 画面延迟越来越大 | 读帧速度跟不上，缓冲累积 | 独立线程只取最新帧 + `BUFFERSIZE=1` |
| GPU 不可用 | 驱动 / OpenVINO 设备未识别 | `ov.Core().available_devices`；回退 `--device CPU` |
| 检测不到目标 | 类别不在 COCO / 置信度太高 / 目标太小 | 换合适模型、降 `--conf`、提高输入尺寸 |

## 10. 交付与后续

### 10.1 安全与合规

- **不要把相机密码写进代码或文档**；统一用 `CAMERA_PASSWORD` 环境变量；
- **不要把 Ultralytics 代码、YOLO11 权重或导出的模型放进交付物**（AGPL-3.0）；
- YOLOX 代码与官方权重均为 Apache-2.0，OpenVINO / OpenCV 为 Apache-2.0 / MIT。

### 10.2 自定义 SOP 类别

COCO 只有通用类别，没有安全帽 / 反光衣 / 工服等。需要时：

1. 按 Ultralytics YOLO 格式标注数据；
2. `legacy/training/yolo2coco.py` 转 YOLOX COCO json；
3. `legacy/training/train_yolox_cpu.py` 微调（或 NVIDIA 机器训练）；
4. `legacy/training/export_yolox_onnx.py` 导出 ONNX；
5. 运行：

```powershell
python tools/yolox_rtsp.py --model custom.onnx --size 640 --names data.yaml
```

### 10.3 多路扩展

当前 `tools/yolox_rtsp.py` 是同步单路循环。多路建议：

- 每路独立解码线程，只保留最新帧；
- OpenVINO `AsyncInferQueue` 做批处理/流水线；
- 参考 `docs/inference-machine-report.md`：YOLOX-S 640 单路 1080p 约 57 FPS，Tiny 416 约 86 FPS，多路优先 Tiny 416。
