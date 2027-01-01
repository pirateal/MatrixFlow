@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-v2\Scripts\python.exe" (
    echo Creating MatrixFlow DayZ Observer v2 environment...
    py -3 -m venv .venv-v2
    if errorlevel 1 (
        echo Python 3 was not found. Install Python 3.11 or newer and try again.
        pause
        exit /b 1
    )
)
call ".venv-v2\Scripts\activate.bat"
python -m pip install --upgrade pip
if errorlevel 1 goto :error
python -m pip install -r requirements-console-v2.txt
if errorlevel 1 goto :error
python dayz_npc_console_v2.py
if errorlevel 1 goto :error
exit /b 0
:error
echo.
echo Setup or launch failed. Check the error above.
pause
exit /b 1
