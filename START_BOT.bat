@echo off
title DatsEscape Championship Bot (sthudel - heist)
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Missing .venv - see README.md for setup.
  pause
  exit /b 1
)
echo ============================================================
echo   DatsEscape Championship Bot - Team sthudel (heist)
echo   Mode: auto (plays test, auto-switches to PROD finals!)
echo   Live Radar: http://127.0.0.1:8765
echo ============================================================
:loop
".venv\Scripts\python.exe" -u bot.py --env auto --mode heist --port 8765
echo [WATCHDOG] Bot exited with code %errorlevel%, restarting in 3s...
timeout /t 3 /nobreak >nul
goto loop
