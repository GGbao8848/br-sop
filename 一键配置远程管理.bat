@echo off
setlocal
chcp 65001 >nul
set "BR_SETUP=%~dp0deploy\ssh\install.ps1"
set "BR_CLIENT="
echo BR-SOP  /  SSH 远程管理配置
echo 请在推理机上以管理员身份运行。此操作授权指定笔记本使用管理员组公钥。
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; try { if(-not (Test-Path -LiteralPath $env:BR_SETUP)){throw 'Missing deploy/ssh/install.ps1'}; if((Get-Service sshd).Status -ne 'Running'){throw 'OpenSSH Server is not running'}; $ip=$env:BR_CLIENT; if(!$ip){$ip=Read-Host 'Laptop Ethernet IPv4'}; if(!$ip){throw 'Missing IP'}; & $env:BR_SETUP -ExpectedFingerprint 'SHA256:SCWyntPYIMV6B+wlVILY3uRnbiRxIviBs7G98aaac0Q' -ClientIPv4 $ip } catch {Write-Host $_.Exception.Message -ForegroundColor Red; exit 1}"
if errorlevel 1 goto failed
echo 公钥配置成功。请返回笔记本验证 SSH 登录。
pause
exit /b 0
:failed
echo 配置失败。请检查管理员权限和上方错误信息。
pause
exit /b 1