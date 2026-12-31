@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3 -m venv .venv
)
call ".venv\Scripts\activate.bat"
python -m pip install -r requirements.txt
python -m pip install -r requirements-dxgi.txt
python dxgi_benchmark.py %*
if errorlevel 1 (
  echo.
  echo DXGI benchmark completed with an error or no fresh frames. See the report above.
  pause
)
endlocal
