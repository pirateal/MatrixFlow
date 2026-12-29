@echo off
setlocal
cd /d "%~dp0"
if not exist .env (
  copy .env.example .env >nul
)
echo Starting MatrixFlow read-only dashboard and telemetry bridge...
docker compose up -d dashboard telemetry
if errorlevel 1 (
  echo.
  echo Docker Compose failed. Install/start Docker Desktop, then retry.
  pause
  exit /b 1
)
echo.
echo Dashboard: http://127.0.0.1:8080
echo The page will show DEMO TELEMETRY until a worker status snapshot is connected.
start "" "http://127.0.0.1:8080"
endlocal
