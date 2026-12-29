@echo off
setlocal
cd /d "%~dp0"
if not exist .env (
  echo Copy .env.example to .env and set WEBTOP_PASSWORD first.
  pause
  exit /b 1
)
findstr /R /C:"^WEBTOP_PASSWORD=$" /C:"^WEBTOP_PASSWORD=set-a-unique-long-password-before-use$" .env >nul
if not errorlevel 1 (
  echo Set a unique WEBTOP_PASSWORD in .env before starting the desktop.
  pause
  exit /b 1
)
echo Starting protected Linux desktop on localhost...
docker compose --profile desktop up -d webtop
if errorlevel 1 (
  pause
  exit /b 1
)
echo Linux desktop: http://127.0.0.1:3001
echo Do not publish this port publicly. Put it behind Cloudflare Access.
start "" "http://127.0.0.1:3001"
endlocal
