@echo off
setlocal
set "BRSOP_CAMERA_PROFILE=%~dp0runs\bench102b.npz"
if not exist "%BRSOP_CAMERA_PROFILE%" (
  echo Missing local calibration: runs\bench102b.npz
  pause
  exit /b 1
)
if not exist "%~dp0runs\bench102_lamp.json" (
  echo Missing local lamp settings: runs\bench102_lamp.json
  pause
  exit /b 1
)
call "%~dp0run_lamp_demo.bat" --unordered %*
