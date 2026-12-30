@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if errorlevel 1 (
  echo Python 3 launcher was not found. Install Python 3.10 or newer.
  pause
  exit /b 1
)

echo Preparing MatrixFlow Unified Workstation...
py -3 setup_local.py --ensure-env
if errorlevel 1 goto failed

echo Starting the local Linux desktop and browser IDE (no login prompts on loopback)...
docker compose up -d webtop code-server
if errorlevel 1 (
  echo Docker Compose could not start. Check Docker Desktop and Linux containers.
  goto failed
)

echo Checking for your existing host Ollama service...
py -3 setup_local.py --check-ollama
if errorlevel 1 (
  echo Host Ollama not found. Starting optional CPU-only bundled Ollama.
  docker compose --profile bundled-llm up -d ollama
  if errorlevel 1 goto failed
  set MATRIXFLOW_OLLAMA_BASE_URL=http://127.0.0.1:11435
  set MATRIXFLOW_BUNDLED_OLLAMA=1
) else (
  set MATRIXFLOW_OLLAMA_BASE_URL=http://127.0.0.1:11434
  set MATRIXFLOW_BUNDLED_OLLAMA=0
)

echo Starting loopback-only workstation control plane...
start "MatrixFlow Workstation API" /min cmd /c "py -3 server.py"
py -3 setup_local.py --wait-api
if errorlevel 1 goto failed

echo.
echo MatrixFlow Unified Workstation is ready.
echo Dashboard:       http://127.0.0.1:8765
echo Linux desktop:   http://127.0.0.1:3001
echo Code workspace:  http://127.0.0.1:8443
echo All services are local-only. Do not publish their ports to the Internet.
start "" "http://127.0.0.1:8765"
exit /b 0

:failed
echo.
echo Workstation startup failed. Review the error above and the Docker Desktop status.
pause
exit /b 1
