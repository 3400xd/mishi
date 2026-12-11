@echo off
title DatsEscape Championship Bot (sthudel - wolfpack v22)
cd /d C:\DatsEscape
echo ============================================================
echo   DatsEscape Championship Bot - Team sthudel (wolfpack v22)
echo   Mode: auto (plays test, auto-switches to PROD finals!)
echo   Live Radar: http://127.0.0.1:8765
echo ============================================================
:loop
C:\DatsEscape\.venv\Scripts\python.exe -u bot.py --env auto --mode wolfpack --port 8765
echo [WATCHDOG] Bot exited with code %errorlevel%, restarting in 3s...
timeout /t 3 /nobreak >nul
goto loop
