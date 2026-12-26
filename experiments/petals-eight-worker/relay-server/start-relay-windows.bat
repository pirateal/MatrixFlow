@echo off
setlocal
cd /d "%~dp0"

if "%MATRIXFLOW_RELAY_PUBLIC_IP%"=="" (
    echo Enter the public IPv4 address for this computer.
    set /p MATRIXFLOW_RELAY_PUBLIC_IP=Public IPv4:
)

if "%MATRIXFLOW_RELAY_PUBLIC_IP%"=="" (
    echo ERROR: MATRIXFLOW_RELAY_PUBLIC_IP is required.
    pause
    exit /b 2
)

if not exist "matrixflow-relay.exe" (
    echo Building MatrixFlow relay server...
    go build -o matrixflow-relay.exe .
    if errorlevel 1 (
        echo ERROR: Go build failed.
        pause
        exit /b 1
    )
)

echo Starting MatrixFlow high-capacity relay.
echo Confirm TCP 4001 and UDP 4001 are forwarded to this PC.
matrixflow-relay.exe -public-ip "%MATRIXFLOW_RELAY_PUBLIC_IP%" -tcp-port 4001 -quic-port 4001 -max-data-mib 256 -max-duration 45m -max-circuits 16
echo Relay process stopped.
pause
