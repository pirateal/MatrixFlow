@echo off
setlocal EnableExtensions
cd /d "%~dp0"
set "LOGFILE=%TEMP%\Daisy-Operator-Client-startup.log"
set "PYTHON=%CD%\.venv\Scripts\python.exe"

> "%LOGFILE%" echo Daisy Operator Client startup diagnostics
>> "%LOGFILE%" echo Started: %DATE% %TIME%
>> "%LOGFILE%" echo Install folder: %CD%
where py >> "%LOGFILE%" 2>&1
if errorlevel 1 goto :python_error
py -3 --version >> "%LOGFILE%" 2>&1
if errorlevel 1 goto :python_error

if not exist "%PYTHON%" (
  echo Creating private Python environment...
  py -3 -m venv .venv >> "%LOGFILE%" 2>&1
  if errorlevel 1 goto :setup_error
)
echo Installing Daisy client dependencies...
"%PYTHON%" -m pip install --disable-pip-version-check --upgrade pip >> "%LOGFILE%" 2>&1
if errorlevel 1 goto :setup_error
"%PYTHON%" -m pip install --disable-pip-version-check -r requirements.txt >> "%LOGFILE%" 2>&1
if errorlevel 1 goto :setup_error
"%PYTHON%" -m pip install --disable-pip-version-check -r requirements-dxgi.txt >> "%LOGFILE%" 2>&1
if errorlevel 1 goto :setup_error

echo Starting Daisy Operator Client...
set "PYTHONFAULTHANDLER=1"
"%PYTHON%" -X faulthandler -u daisy_operator_client.py >> "%LOGFILE%" 2>&1
set "APP_EXIT=%ERRORLEVEL%"
if not "%APP_EXIT%"=="0" goto :app_error
echo Daisy closed normally.
pause
exit /b 0

:python_error
echo Python 3 was not found. Install Python 3.11+ with the Python launcher.
goto :show_error
:setup_error
echo Python environment setup failed.
goto :show_error
:app_error
echo Daisy exited with code %APP_EXIT%.
:show_error
echo.
type "%LOGFILE%"
echo.
echo Full log: "%LOGFILE%"
pause
exit /b 1
