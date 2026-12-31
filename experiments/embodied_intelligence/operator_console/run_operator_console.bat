@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "LOGFILE=%TEMP%\MatrixFlow-OperatorConsole-v3-startup.log"
set "PYTHON=%CD%\.venv\Scripts\python.exe"

> "%LOGFILE%" echo MatrixFlow Operator Console v3 startup diagnostics
>> "%LOGFILE%" echo Started: %DATE% %TIME%
>> "%LOGFILE%" echo Install folder: %CD%
>> "%LOGFILE%" echo.

echo.
echo MatrixFlow Agent Operator Console v3
echo Diagnostic log: "%LOGFILE%"
echo.

where py >> "%LOGFILE%" 2>&1
if errorlevel 1 goto :python_error

py -3 --version >> "%LOGFILE%" 2>&1
if errorlevel 1 goto :python_error

if not exist "%PYTHON%" (
    echo Creating the private Python environment...
    py -3 -m venv ".venv" >> "%LOGFILE%" 2>&1
    if errorlevel 1 goto :setup_error
)

echo Checking and installing client dependencies...
"%PYTHON%" -m pip install --disable-pip-version-check --upgrade pip >> "%LOGFILE%" 2>&1
if errorlevel 1 goto :setup_error

"%PYTHON%" -m pip install --disable-pip-version-check -r requirements.txt >> "%LOGFILE%" 2>&1
if errorlevel 1 goto :setup_error

echo Starting the operator console...
>> "%LOGFILE%" echo.
>> "%LOGFILE%" echo Launching matrixflow_operator_console.py at %DATE% %TIME%
set "PYTHONFAULTHANDLER=1"
"%PYTHON%" -X faulthandler -u matrixflow_operator_console.py >> "%LOGFILE%" 2>&1
set "APP_EXIT=%ERRORLEVEL%"

echo.
if not "%APP_EXIT%"=="0" goto :app_error

echo The operator console closed normally.
echo Diagnostic log: "%LOGFILE%"
echo.
echo If you did not close the window yourself, send us this log.
pause
exit /b 0

:python_error
>> "%LOGFILE%" echo Python launcher check failed.
echo Python 3 could not be found by the Windows Python launcher.
goto :show_error

:setup_error
>> "%LOGFILE%" echo Python environment setup failed with exit code %ERRORLEVEL%.
echo Python environment or dependency setup failed.
goto :show_error

:app_error
>> "%LOGFILE%" echo Operator console exited with code %APP_EXIT%.
echo The operator console failed with exit code %APP_EXIT%.

:show_error
echo.
echo ===== Diagnostic output =====
type "%LOGFILE%"
echo.
echo Full diagnostic log saved at:
echo "%LOGFILE%"
echo.
pause
exit /b 1
