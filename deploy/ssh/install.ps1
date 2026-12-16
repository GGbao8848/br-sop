#Requires -RunAsAdministrator
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$ExpectedFingerprint,
    [Parameter(Mandatory)][ipaddress]$ClientIPv4
)
$ErrorActionPreference = 'Stop'
if ($ClientIPv4.AddressFamily -ne 'InterNetwork') { throw 'IPv4 required' }
$pub = Join-Path $PSScriptRoot 'br-sop.pub'
$key = [IO.File]::ReadAllText($pub).Trim()
if ($key -cnotmatch '^ssh-ed25519 [A-Za-z0-9+/=]+ br-sop-deploy$') { throw 'Unexpected public key format' }
$info = ssh-keygen.exe -l -E sha256 -f $pub
if ($LASTEXITCODE -ne 0 -or ($info -split '\s+')[1] -cne $ExpectedFingerprint.Trim()) { throw 'Fingerprint mismatch' }
$target = Join-Path $env:ProgramData 'ssh\administrators_authorized_keys'
if (!(Test-Path -LiteralPath $target)) { New-Item -ItemType File -Path $target | Out-Null }
if ((Get-Item -LiteralPath $target).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Unexpected link' }
icacls.exe $target /inheritance:r /grant:r '*S-1-5-32-544:F' '*S-1-5-18:F'
if ($LASTEXITCODE -ne 0) { throw 'ACL update failed' }
$line = 'from="' + $ClientIPv4.IPAddressToString + '" ' + $key
$existing = [IO.File]::ReadAllLines($target)
if ($existing -ccontains $line) { Write-Output 'Already installed'; return }
if ($existing -cmatch [regex]::Escape($key.Split(' ')[1])) { throw 'Key already exists with different options. Review manually.' }
[IO.File]::AppendAllText($target,[Environment]::NewLine + $line + [Environment]::NewLine,[Text.Encoding]::ASCII)
Write-Output "Installed $info"
