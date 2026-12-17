@echo off
cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"
set "OPENBLAS_NUM_THREADS=1"
.venv\Scripts\python.exe cue_view.py
if errorlevel 1 (
  pause
  exit /b 1
)
start "" "runs\cue-v1\MemoryLab.html"
