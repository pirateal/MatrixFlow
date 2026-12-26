@echo off
setlocal

net session >nul 2>&1
if errorlevel 1 (
    echo ERROR: Run this file as Administrator.
    echo Right-click the file and choose "Run as administrator".
    pause
    exit /b 1
)

echo Removing MatrixFlow Relay v2 firewall rules...
netsh advfirewall firewall delete rule name="MatrixFlow Relay TCP 4001" dir=in
netsh advfirewall firewall delete rule name="MatrixFlow Relay UDP 4001" dir=in

echo.
echo MatrixFlow relay firewall rules removed.
pause
