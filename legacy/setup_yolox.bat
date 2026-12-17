@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
echo ============================================================
echo  YOLOX (Apache-2.0) inference environment - no NVIDIA needed
echo ============================================================

where uv >nul 2>nul
if errorlevel 1 (
  echo [ERROR] uv not found.
  echo Install:  powershell -c "irm https://astral.sh/uv/install.ps1 ^| iex"
  pause
  exit /b 1
)

echo.
echo [1/3] Creating Python 3.11 venv ...
uv venv --python 3.11 .venv-yolox || goto :err

echo.
echo [2/3] Installing OpenVINO + runtime deps ...
uv pip install --python .venv-yolox\Scripts\python.exe openvino numpy opencv-python pyyaml flask || goto :err

echo.
echo [3/3] Checking devices ...
.venv-yolox\Scripts\python.exe -c "import openvino as ov; c=ov.Core(); print('OpenVINO', ov.__version__); print('devices:', c.available_devices); print('GPU:', c.get_property('GPU','FULL_DEVICE_NAME') if 'GPU' in c.available_devices else 'N/A')"

echo.
echo Done. Run:  legacy\benchmarks\run_yolox_bench.bat  (benchmark)
echo             legacy\web\run_web.bat         (realtime web UI)
pause
exit /b 0

:err
echo.
echo [ERROR] setup failed.
pause
exit /b 1
