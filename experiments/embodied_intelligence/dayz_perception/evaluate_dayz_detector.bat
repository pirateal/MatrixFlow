@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3 -m venv .venv
)
call ".venv\Scripts\activate.bat"
echo.
echo Review the Ultralytics model and licensing terms before evaluation.
python -m pip install -r requirements-training.txt
python evaluate_yolo_detector.py %*
if errorlevel 1 (
  echo.
  echo Evaluation stopped with an error. See the message above.
  pause
)
endlocal
