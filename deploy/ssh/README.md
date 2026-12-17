# BR-SOP 部署公钥

仅用于使用 Windows OpenSSH 默认管理员配置的推理机。管理员公钥文件由管理员组共享，此授权覆盖匹配该配置的管理员账号。脚本将新密钥限制为指定的笔记本有线 IPv4。若只允许特定账号，请先配置账号专用授权文件，不运行此脚本。

在推理机管理员 PowerShell 中，从仓库根目录执行。先审阅脚本，指纹从笔记本独立取得，不能只信仓库内的值。

~~~powershell
# 使用已核对的运维版本，不切换现场运行分支。
Get-Content .\deploy\ssh\install.ps1
.\deploy\ssh\install.ps1 -ExpectedFingerprint (Read-Host "Laptop key SHA256 fingerprint") -ClientIPv4 (Read-Host "Laptop Ethernet IPv4")
~~~

原根目录的 `一键配置远程管理.bat` 现与脚本放在本目录。已有远程访问不需要重新运行授权脚本。

笔记本上用以下命令核对指纹并验证登录。首次连接另行核对服务器主机指纹。

~~~powershell
ssh-keygen -lf "$HOME\.ssh\br-sop.pub"
$station = Read-Host "Station IPv4"
ssh -o IdentitiesOnly=yes -i "$HOME\.ssh\br-sop" "Admin@$station" "hostname && whoami"
~~~

撤销时在推理机的 ProgramData\ssh\administrators_authorized_keys 中仅删除对应公钥行。更换笔记本地址前应重新检查来源限制。私钥禁止提交或复制到推理机。

参考 [Microsoft Windows OpenSSH 密钥管理](https://learn.microsoft.com/en-us/windows-server/administration/openssh/openssh_keymanagement)。
