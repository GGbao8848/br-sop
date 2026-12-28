@echo off
setlocal
set "BRSOP_CAMERA_PROFILE=%~dp0runs\camera_profile.npz"
if not exist "%BRSOP_CAMERA_PROFILE%" (
  echo Missing local calibration: runs\camera_profile.npz
  pause
  exit /b 1
)
call "%~dp0run_lamp_demo.bat" %*
exit /b %errorlevel%
