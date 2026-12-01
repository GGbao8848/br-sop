@echo off
setlocal
cd /d "%~dp0"
if not exist .venv-yolox\Scripts\python.exe (
  echo [ERROR] .venv-yolox not found. Run setup_yolox.bat first.
  pause
  exit /b 1
)
echo ============================================================
echo  YOLOX inference benchmark (OpenVINO CPU + GPU)
echo ============================================================
.venv-yolox\Scripts\python.exe yolox_bench.py %*
echo.
echo Results: yolox_bench_result.json
pause
