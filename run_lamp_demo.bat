@echo off
setlocal
cd /d "%~dp0"
if exist ".venv-station\Scripts\python.exe" (
  set "BRSOP_DEVICE=GPU"
  set "PY=.venv-station\Scripts\python.exe"
) else (
  set "BRSOP_DEVICE=CPU"
  set "PY=.venv-yolox\Scripts\python.exe"
)
if not exist "%PY%" (
  echo Missing BR-SOP Python environment.
  pause
  exit /b 1
)
"%PY%" -X utf8 tools\field_station.py --lamp-demo --channel 102 %*
if errorlevel 1 (
  pause
  exit /b 1
)
