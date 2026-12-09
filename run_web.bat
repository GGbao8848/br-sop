@echo off
setlocal
cd /d "%~dp0"

if not exist .venv-yolox\Scripts\python.exe (
  echo [ERROR] .venv-yolox not found. Run setup_yolox.bat first.
  pause
  exit /b 1
)

echo ============================================================
echo  YOLOX + OpenVINO realtime web UI
echo  http://127.0.0.1:8000
echo  LAN access: run_web.bat --host 0.0.0.0
echo ============================================================
.venv-yolox\Scripts\python.exe web_detect.py --open %*
pause
