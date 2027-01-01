@echo off
setlocal
cd /d "%~dp0..\.."
echo Starting MatrixFlow Friends Showcase...
start "MatrixFlow Showcase Server" cmd /k python experiments\showcase\server.py
timeout /t 2 /nobreak >nul
start "" http://127.0.0.1:8765
