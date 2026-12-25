@echo off
setlocal
cd /d "%~dp0"
set SRC=fp4_weighted_4d_residue_amortization.cpp
set EXE=pass65_residue_amortization.exe
set OUT=pass65_windows_residue_amortization.jsonl

where cl >nul 2>nul
if %errorlevel%==0 (
  echo Building Pass65 residue amortisation benchmark with MSVC...
  cl /nologo /O2 /std:c++17 /EHsc "%SRC%" /Fe:"%EXE%"
  if errorlevel 1 exit /b 1
) else (
  where g++ >nul 2>nul
  if %errorlevel%==0 (
    echo Building Pass65 residue amortisation benchmark with MinGW GCC...
    g++ -O3 -std=c++17 -pthread -Wall -Wextra -Wno-return-type -pedantic "%SRC%" -o "%EXE%"
    if errorlevel 1 exit /b 1
  ) else (
    echo ERROR: MSVC cl.exe or MinGW-w64 g++.exe is required.
    exit /b 2
  )
)

echo.
echo ==== Pass65 scalar-oracle and setup-accounting tests ====
python test_fp4_weighted_4d_residue_amortization.py
if errorlevel 1 exit /b 1

if exist "%OUT%" del "%OUT%"
echo.
for %%S in (8 12 16 20 22 24) do (
  for %%I in (1 2 4 8 16 32) do (
    echo ==== Pass65 side %%S iterations %%I ====
    "%EXE%" --tiles %%S --iterations %%I --repeats 15 >> "%OUT%"
    if errorlevel 1 exit /b 1
  )
)
echo.
echo Results saved to %CD%\%OUT%
type "%OUT%"
endlocal
