@echo off
setlocal
cd /d "%~dp0..\.." || exit /b 1
if not exist .venv-yolox\Scripts\python.exe (
  echo [ERROR] .venv-yolox not found. Run legacy\setup_yolox.bat first.
  pause
  exit /b 1
)
echo ============================================================
echo  YOLOX inference benchmark (OpenVINO CPU + GPU)
echo ============================================================
.venv-yolox\Scripts\python.exe tools\yolox_bench.py %*
echo.
echo Results: yolox_bench_result.json
pause
