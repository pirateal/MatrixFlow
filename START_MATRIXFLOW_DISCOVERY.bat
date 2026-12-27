@echo off
setlocal
title MatrixFlow Hardware Discovery
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
  echo Python 3 was not found. Install Python 3 and try again.
  pause
  exit /b 1
)

for /f %%T in ('python -c "import secrets; print(secrets.token_urlsafe(32))"') do set "MF_DISCOVERY_TOKEN=%%T"
if not defined MF_DISCOVERY_TOKEN (
  echo Could not generate a secure discovery token.
  pause
  exit /b 1
)

set "PYTHONPATH=%CD%\experiments\distributed_tcp_fabric"
echo.
echo MatrixFlow hardware discovery is starting.
echo Open this address on this Windows computer:
echo http://127.0.0.1:8780/
echo.
echo Private runner connection token (keep it secret):
echo %MF_DISCOVERY_TOKEN%
echo.
echo Do not expose TCP 8780 to the public internet.
echo Press Ctrl+C to stop the discovery server.
echo.
python "%CD%\experiments\distributed_tcp_fabric\mf_discovery.py" hub --host 0.0.0.0 --port 8780
pause
