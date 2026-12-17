# BR-SOP 推理机首次接入与远程部署

> 历史资料，不是当前部署步骤。现用入口见 [部署说明](../../README.md)。

2026-12-16 · Windows 11 IoT 企业版 · Intel Core Ultra 5 225H / Intel Arc 130T

## 现场与分工

笔记本、推理机和两台相机接同一台交换机。笔记本有线链路协商为 100 Mbps。现场曾测得推理机三次 Ping 均小于 1 ms，无丢包，但第一次连接 TCP 22 超时。Ping 只能证明当时网络可达。连接超时还需在推理机核对服务、监听端口及防火墙。相机网段能互通也不代表推理机能够访问 GitHub 或 Windows 更新。

笔记本负责开发和结果分析。推理机负责双路采集、本地推理、录像及逐件复核。SSH 用于维护命令，SFTP 通过同一个服务传送私有包。操作员在推理机本地桌面使用生产界面，避免远程桌面切换影响值班。远程维护不修改海康配置，不接管 PLC、联锁或放行。

## 第一次在推理机上拉代码

先在推理机普通 PowerShell 中确认 Git 可用。以下命令在选好的工作目录执行。第一次启用远程服务前需要本机操作。没有互联网时，可由笔记本通过批准的内部介质传递代码及离线依赖。

~~~powershell
git clone --branch codex/field-review --single-branch https://github.com/GGbao8848/br-sop.git
Set-Location br-sop
git log -1 --oneline
~~~

已有仓库时先进入仓库，确认 git status 没有冲突或需要保留的修改，再执行以下命令。遇到分叉先保留本机工作，不强制覆盖。

~~~powershell
git status --short
git fetch origin
git switch codex/field-review
git pull --ff-only origin codex/field-review
~~~

## 在推理机管理员 PowerShell 设置 OpenSSH

先运行 ipconfig 确认有线地址。下面按提示输入笔记本有线 IPv4 和推理机有线 IPv4。适用于首次安装、默认 TCP 22 的专用推理机。已有远程管理规则的机器请先由管理员核对，避免影响原有运维。Windows 可选功能未安装时可能需要 Windows 更新或与系统版本匹配的离线功能源。

~~~powershell
$ErrorActionPreference = 'Stop'
$client = [ipaddress](Read-Host 'Laptop Ethernet IPv4')
$server = [ipaddress](Read-Host 'Station Ethernet IPv4')
Get-NetIPAddress -IPAddress $server.IPAddressToString -AddressFamily IPv4 -ErrorAction Stop
$cap = Get-WindowsCapability -Online -Name 'OpenSSH.Server~~~~0.0.1.0'
if ($cap.State -ne 'Installed') {
    $install = Add-WindowsCapability -Online -Name $cap.Name
    if ($install.RestartNeeded) { throw 'Restart Windows and run this section again' }
}
$rule = 'OpenSSH-Server-In-TCP'
if (Get-NetFirewallRule -Name $rule -ErrorAction SilentlyContinue) {
    Set-NetFirewallRule -Name $rule -Enabled True -Action Allow -Profile Any -LocalAddress $server.IPAddressToString -RemoteAddress $client.IPAddressToString
} else {
    New-NetFirewallRule -Name $rule -DisplayName 'OpenSSH Server (sshd)' -Direction Inbound -Action Allow -Profile Any -Protocol TCP -LocalPort 22 -LocalAddress $server.IPAddressToString -RemoteAddress $client.IPAddressToString
}
Set-Service -Name sshd -StartupType Automatic
Start-Service sshd
Get-Service sshd
Get-NetTCPConnection -State Listen -LocalPort 22
Get-NetFirewallRule -Name $rule | Get-NetFirewallAddressFilter
ssh-keygen -lf "$env:ProgramData\ssh\ssh_host_ed25519_key.pub"
~~~

核对服务状态为 Running，监听端口为 22。上面的规则只允许指定地址，若另有允许端口 22 的规则，需一并核对。不要关闭防火墙或做公网端口映射。如有多台维护机，请逐台核对来源限制，详见 [局域网访问与防火墙排查](lan-access-firewall.md)。切回日常 Windows 用户运行 whoami 确认登录账号。相机账号与 Windows 账号相互独立。

## 从笔记本验收连接

~~~powershell
$station = Read-Host 'Station Ethernet IPv4'
$userName = Read-Host 'Station Windows login'
Test-NetConnection $station -Port 22
ssh -o HostKeyAlgorithms=ssh-ed25519 -l $userName $station
~~~

只有 TcpTestSucceeded 为 True 才继续。首次登录核对推理机屏幕上的 SHA256 主机指纹，匹配后再接受。密码仅在本地终端交互输入，不写在聊天、命令行或仓库。登录后用 hostname 和 whoami 核对目标，再用 exit 退出。后续无人值守维护可单独配置用户公钥，私钥留在笔记本。

在笔记本仓库根目录运行 SFTP，登录后用 pwd 确认目标目录。传输完成后在推理机将包放到仓库上一级目录。

~~~powershell
sftp "$userName@$station"
~~~

~~~text
pwd
put runs/BR-SOP-private-20261216.zip
bye
~~~

约 499 MB 的私有包在 100 Mbps 链路上的理论传输时间约 40 秒，建议停班时传输，避免与相机争用带宽。包内含真实录像及标定，仅限授权设备。只拉 GitHub 代码无法替代私有包。

## 部署、验收和回传

继续执行[按日期部署清单](arc-deployment-20261216.md)。完成 Python 3.11 环境、私有包核验及设备预检后，在推理机交互桌面运行 CPU 和指定 GPU 的整班回放。只在离线验收后启用现场 102 子码流。新机器需重新填写本机加密保存的相机凭据。

回传前核对四轮结果、第三轮空件、末轮 P11、时间缺口和亮绿延迟。只提交脱敏统计，回到原会话提供提交号。不得提交现场地址、密码、私钥、原片、截图、模型或标定。若暂不需要远程管理，在推理机本地管理员终端停止 sshd 并按现场维护策略恢复防火墙规则。

参考 [Microsoft Learn · Windows OpenSSH 安装与首次连接](https://learn.microsoft.com/en-us/windows-server/administration/openssh/openssh_install_firstuse)。
