# BR-SOP 推理机部署与结果回传清单

> 历史资料，不是当前部署步骤。现用入口见 [部署说明](../../README.md)。

计划日期为 2026-12-16 至 12-18，按设备实际到位时间顺延。目标环境为 Windows x64、Python 3.11、Intel GPU。使用交互式桌面运行。

## 12 月 16 日　准备

- [x] 工程分支 codex/field-review，默认 102 子码流。推理设备默认 CPU。
- [x] 在原电脑准备 BR-SOP-private-20261216.zip。经内部许可的离线介质传输。包内有真实现场原片、标定、截图、模型及哈希清单，禁止上传 GitHub。
- [ ] 推理机安装 Git、带 Tk 的 Python 3.11 和适配显卡的 Intel 驱动。记录实际驱动版本、供电模式、内存、可用空间。不要记录账号、设备序列号或网络地址。
- [ ] 克隆代码，将私有包放在仓库上一级目录，解压到新克隆的根目录。

~~~powershell
git clone -b codex/field-review https://github.com/GGbao8848/br-sop.git
Set-Location br-sop
py -3.11 -m venv .venv-yolox
$py = ".\.venv-yolox\Scripts\python.exe"
& $py -m pip install -r tools/requirements-station.txt
Expand-Archive -LiteralPath ..\BR-SOP-private-20261216.zip -DestinationPath .
& $py -X utf8 tools/arc_acceptance.py
Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion
~~~

## 12 月 17 日　整班验收

- [ ] 预检应列出 CPU 和目标 Intel GPU。按设备全名选对卡。若只有 CPU，先处理驱动，不得把 CPU 结果标成 GPU。
- [ ] 关闭其他推理和采集任务，保持相同供电模式。下面 GPU.0 是示例，替换为实际 ID。脚本运行单测，再在独立进程中各跑一次 CPU 和 GPU。任一失败均不生成完整对比。
- [ ] 检查两次各 13010 帧、四轮、三次离台、第三轮空件、第四轮 P11。笔记本离线基线依次确认 10、10、0、1 个点，共 21 次首次、4 次重复、5 次待复核。前两轮 P01 弱光不能直接补绿。核对 same_events 和 archive_issues，若有差异保留本机明细。
- [ ] 记录整班秒数、录像入队耗时、判定到亮绿及动作中心帧到亮绿的中位数与 P95。整班为非限速本地回放，不等于现场网络延时。GPU 只加速工具推理。
- [ ] 离线完成后再现场试跑。新电脑首次填写共用相机凭据，选择 102。验证换件、遮挡、掉帧及复核并行。不得改海康设置或连接 PLC。

~~~powershell
& $py -X utf8 tools/arc_acceptance.py --gpu GPU.0
# 现场试跑时再执行以下两行
$env:BRSOP_DEVICE="GPU.0"
& $py tools/field_station.py
~~~

## 12 月 18 日　回传与复盘

- [ ] 仅在上一步成功后回传。核对脚本最后打印的 JSON 文件名，确认无敏感内容。可在该 JSON 补充 Intel 驱动版本和供电模式。原片、截图、时钟、配置、权重、日志与本机路径均不回传。
- [ ] 在专用新克隆中执行以下命令。只暂存实际生成的单个文件，核对暂存列表。若推送冲突，先取回远端更新，不强推。

~~~powershell
$file = Read-Host "输入本次输出的 docs/benchmarks/station-日期-时间.json"
Get-Content -LiteralPath $file
git add -- $file
git diff --cached --name-only
git commit -m "Record inference workstation CPU and Intel GPU replay metrics" -- $file
git push origin HEAD:codex/field-review
git rev-parse HEAD
~~~

- [ ] 回到原会话，提供提交号。先检查轮次、缺帧、动作摘要和检测差异，再对照延迟与吞吐量确定下一轮优化。若失败，仅带回脱敏错误类别和版本信息。
