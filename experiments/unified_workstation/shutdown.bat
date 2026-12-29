@echo off
setlocal
cd /d "%~dp0"
docker compose stop webtop code-server
if errorlevel 1 (
  echo Shutdown returned an error. Check Docker Desktop.
  pause
  exit /b 1
)
echo Linux desktop and code workspace stopped.
echo The workstation control page remains available for a later restart.
