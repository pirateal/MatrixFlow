@echo off
setlocal
cd /d "%~dp0"
echo This creates a PUBLIC temporary URL for the read-only MatrixFlow dashboard.
echo Do not use this for the Linux desktop or any control interface.
echo Anyone with the generated URL can view the sanitized dashboard.
echo.
where cloudflared >nul 2>nul
if errorlevel 1 (
  echo cloudflared is not installed or is not on PATH.
  echo Install Cloudflare Tunnel client, then run this file again.
  pause
  exit /b 1
)
echo Checking local dashboard...
curl -fsS http://127.0.0.1:8080/healthz >nul
if errorlevel 1 (
  echo Dashboard is not running. Run start-local.bat first.
  pause
  exit /b 1
)
echo.
echo Starting temporary Cloudflare Quick Tunnel. Keep this window open.
echo Press Ctrl+C to stop the public preview.
cloudflared tunnel --url http://127.0.0.1:8080
endlocal
