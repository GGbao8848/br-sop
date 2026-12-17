@echo off
setlocal
cd /d "%~dp0..\.." || exit /b 1
if not exist ".venv-yolox\Scripts\pythonw.exe" (
  echo Missing .venv-yolox. See docs\archive\field.md
  pause
  exit /b 1
)
start "" ".venv-yolox\Scripts\pythonw.exe" "tools\field_station.py"
