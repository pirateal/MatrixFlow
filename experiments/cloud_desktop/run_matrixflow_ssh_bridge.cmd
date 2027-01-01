@echo off
setlocal
title MatrixFlow SSH Bridge for PuTTY

echo MatrixFlow temporary SSH bridge
echo.
set /p MATRIXFLOW_DESKTOP_URL=Paste the desktop URL from the GitHub Actions Summary: 
if "%MATRIXFLOW_DESKTOP_URL%"=="" (
  echo No desktop URL supplied.
  pause
  exit /b 1
)

where py >nul 2>nul
if errorlevel 1 (
  echo Python 3 launcher "py" was not found. Install Python 3 from python.org first.
  pause
  exit /b 1
)

py -3 -m pip install --user --upgrade websocket-client
if errorlevel 1 (
  echo Could not install websocket-client.
  pause
  exit /b 1
)

echo.
echo Enter the one-run bridge ticket when prompted. The ticket will not be shown.
py -3 "%~dp0ssh_bridge_client.py" --url "%MATRIXFLOW_DESKTOP_URL%"
pause
