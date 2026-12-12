@echo off
setlocal
title DatsEscape - HEIST - FINALS
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "OPENBLAS_NUM_THREADS=1"
if not exist ".venv\Scripts\python.exe" (
  echo Missing .venv - see README.md for setup.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -u finals.py %*
set "result=%errorlevel%"
if not "%result%"=="0" pause
exit /b %result%
