@echo off
setlocal
cd /d "%~dp0..\.." || exit /b 1
echo ============================================================
echo  YOLO on Intel Arc 130T - environment setup
echo  Python 3.11 + PyTorch XPU (training) + OpenVINO (inference)
echo ============================================================

where uv >nul 2>nul
if errorlevel 1 (
  echo [ERROR] uv not found.
  echo Install it first:  powershell -c "irm https://astral.sh/uv/install.ps1 ^| iex"
  pause
  exit /b 1
)

echo.
echo [1/4] Creating Python 3.11 virtual environment ...
uv venv --python 3.11 .venv || goto :err

echo.
echo [2/4] Installing ultralytics + OpenVINO (PyPI) ...
uv pip install --python .venv\Scripts\python.exe ultralytics openvino onnx || goto :err

echo.
echo [3/4] Replacing torch with Intel XPU build (PyTorch 2.9.1 + XPU) ...
uv pip install --python .venv\Scripts\python.exe --no-deps --reinstall ^
  "torch==2.9.1+xpu" "torchvision==0.24.1+xpu" ^
  --index-url https://download.pytorch.org/whl/xpu || goto :err

echo.
echo [4/4] Checking Intel GPU availability ...
.venv\Scripts\python.exe -c "import torch; print('torch', torch.__version__); print('xpu_available =', torch.xpu.is_available()); print('device =', torch.xpu.get_device_name(0) if torch.xpu.is_available() else 'N/A')"

echo.
echo Setup finished. Now run:  legacy\benchmarks\run_bench.bat
pause
exit /b 0

:err
echo.
echo [ERROR] Setup failed. Check network / disk space, then retry.
pause
exit /b 1
