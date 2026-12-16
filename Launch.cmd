@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" if exist "Primordia.html" (
  start "" "Primordia.html"
  exit /b
)
set "TEMP=%CD%\.cache\tmp"
set "TMP=%TEMP%"
set "PYTHONDONTWRITEBYTECODE=1"
if not exist "%TEMP%" mkdir "%TEMP%"
if not exist ".venv\Scripts\python.exe" (
  echo Follow README setup first.
  pause
  exit /b 1
)
if not exist "runs\vision-11\metrics.json" (
  .venv\Scripts\python.exe vision.py --seed 11
  if errorlevel 1 (
    pause
    exit /b 1
  )
)
.venv\Scripts\python.exe export_lab.py
if errorlevel 1 (
  pause
  exit /b 1
)
start "" "Primordia.html"
