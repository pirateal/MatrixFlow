@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3 -m venv .venv
)
call ".venv\Scripts\activate.bat"
python -m pip install -r requirements.txt
python -m pip install -r requirements-dxgi.txt
python dxgi_capture_preview.py
if errorlevel 1 (
  echo.
  echo DXGI capture preview stopped with an error. See the message above.
  pause
)
endlocal
