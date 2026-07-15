@echo off
REM One-click launcher for the presentation demo.
REM Double-click this file (or run it from any terminal) and it will always
REM switch to its own folder first, so it does not matter where you start from.

cd /d "%~dp0"
python demo.py

echo.
echo (Demo finished. Press any key to close this window.)
pause >nul
