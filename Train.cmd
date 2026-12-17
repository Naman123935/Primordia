@echo off
cd /d "%~dp0"
set "TEMP=%CD%\.cache\tmp"
set "TMP=%TEMP%"
set "PYTHONDONTWRITEBYTECODE=1"
set "OPENBLAS_NUM_THREADS=1"
if not exist "%TEMP%" mkdir "%TEMP%"
if not exist ".venv\Scripts\python.exe" (
  echo Follow README setup first.
  pause
  exit /b 1
)
.venv\Scripts\python.exe training.py --open
if errorlevel 1 pause
