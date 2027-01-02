@echo off
setlocal
set "MODEL=%MATRIXFLOW_MODEL%"
if "%MODEL%"=="" set "MODEL=deepseek-coder:1.3b"
set "OLLAMA_URL=http://127.0.0.1:11434"
set "CUDA_VISIBLE_DEVICES=-1"
set "HIP_VISIBLE_DEVICES=-1"
set "ROCR_VISIBLE_DEVICES=-1"
set "OLLAMA_NUM_PARALLEL=1"
set "OLLAMA_MAX_LOADED_MODELS=1"
set "OLLAMA_KEEP_ALIVE=15m"

where ollama >nul 2>nul
if errorlevel 1 (
  echo Ollama was not found. Install Ollama first.
  exit /b 1
)

curl -fsS "%OLLAMA_URL%/api/tags" >nul 2>nul
if errorlevel 1 (
  echo Starting Ollama...
  start "MatrixFlow Ollama" /min ollama serve
  for /L %%i in (1,1,30) do (
    curl -fsS "%OLLAMA_URL%/api/tags" >nul 2>nul
    if not errorlevel 1 goto ready
    timeout /t 1 /nobreak >nul
  )
  echo Ollama did not become ready at %OLLAMA_URL%.
  exit /b 1
)

:ready
echo MatrixFlow agent terminal - model %MODEL%
ollama pull "%MODEL%"
python "%~dp0terminal.py" --url "%OLLAMA_URL%" --model "%MODEL%"
endlocal
