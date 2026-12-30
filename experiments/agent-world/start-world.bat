@echo off
setlocal
cd /d "%~dp0"
echo Starting MatrixFlow Agent World...
python server.py
if errorlevel 1 (
  echo.
  echo Could not start the server. Check that Python 3 is installed.
  pause
)
