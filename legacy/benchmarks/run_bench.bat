@echo off
setlocal
cd /d "%~dp0..\.." || exit /b 1
if not exist .venv\Scripts\python.exe (
  echo [ERROR] .venv not found. Run legacy\benchmarks\setup_arc.bat first.
  pause
  exit /b 1
)
echo ============================================================
echo  YOLO11n benchmark: inference + 1-epoch training test
echo ============================================================
.venv\Scripts\python.exe legacy\benchmarks\yolo_bench.py --train-test --train-device auto
echo.
echo Done. Results: bench_result.json
pause
