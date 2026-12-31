@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3 -m venv .venv
)
call ".venv\Scripts\activate.bat"
echo.
echo NOTE: Ultralytics training code and models have AGPL-3.0 licensing by default.
echo Review requirements-training.txt and LICENSING.md before installation or use.
echo.
python -m pip install -r requirements-training.txt
python train_yolo_detector.py %*
if errorlevel 1 (
  echo.
  echo Training stopped with an error. See the message above.
  pause
)
endlocal
