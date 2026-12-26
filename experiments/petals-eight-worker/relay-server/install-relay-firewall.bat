@echo off
setlocal

net session >nul 2>&1
if errorlevel 1 (
    echo ERROR: Run this file as Administrator.
    echo Right-click the file and choose "Run as administrator".
    pause
    exit /b 1
)

echo Adding inbound Windows Defender Firewall rules for MatrixFlow Relay v2...
netsh advfirewall firewall add rule name="MatrixFlow Relay TCP 4001" dir=in action=allow protocol=TCP localport=4001 profile=any
if errorlevel 1 (
    echo ERROR: Could not add the TCP rule.
    pause
    exit /b 1
)

netsh advfirewall firewall add rule name="MatrixFlow Relay UDP 4001" dir=in action=allow protocol=UDP localport=4001 profile=any
if errorlevel 1 (
    echo ERROR: Could not add the UDP rule.
    pause
    exit /b 1
)

echo.
echo Firewall rules installed.
echo You must also forward TCP 4001 and UDP 4001 on your router to this PC.
echo The relay peer allow-list still restricts which libp2p peers may use the service.
pause
