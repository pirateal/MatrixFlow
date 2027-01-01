@echo off
setlocal
cd /d "%~dp0..\.."
echo Starting MatrixFlow Friends Showcase...
start "" http://127.0.0.1:8765
python experiments\showcase\server.py
if errorlevel 1 (
  echo.
  echo Could not start the showcase. Check that Python 3 is installed.
  pause
)
