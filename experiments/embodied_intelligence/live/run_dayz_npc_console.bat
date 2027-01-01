@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Creating MatrixFlow DayZ console environment...
    py -3 -m venv .venv
    if errorlevel 1 (
        echo Python 3 was not found. Install Python 3.11 or newer and try again.
        pause
        exit /b 1
    )
)
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
if errorlevel 1 goto :error
python -m pip install -r requirements-console.txt
if errorlevel 1 goto :error
python dayz_npc_console.py
if errorlevel 1 goto :error
exit /b 0
:error
echo.
echo Setup or launch failed. Check the error above.
pause
exit /b 1
