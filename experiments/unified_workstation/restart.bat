@echo off
setlocal
cd /d "%~dp0"
docker compose up -d --force-recreate webtop code-server
if errorlevel 1 (
  echo Restart failed. Run start-local.bat or inspect Docker Desktop.
  pause
  exit /b 1
)
echo Linux desktop and code workspace restarted.
