@echo off
setlocal
cd /d "%~dp0"
set SRC=fp4_persistent_packed_amortization.cpp
set EXE=fp4_persistent_packed_amortization.exe

where cl >nul 2>nul
if %errorlevel%==0 (
  echo Building Pass37 with MSVC AVX2...
  cl /nologo /O2 /arch:AVX2 /std:c++17 /EHsc "%SRC%" /Fe:"%EXE%"
  if errorlevel 1 exit /b 1
) else (
  where g++ >nul 2>nul
  if %errorlevel%==0 (
    echo Building Pass37 with MinGW GCC AVX2...
    g++ -O3 -std=c++17 -mavx2 -fno-tree-vectorize -fno-tree-slp-vectorize "%SRC%" -o "%EXE%"
    if errorlevel 1 exit /b 1
  ) else (
    echo ERROR: MSVC cl.exe or MinGW-w64 g++.exe is required.
    exit /b 2
  )
)
echo.
echo Running Pass37 persistent packed-state amortization benchmark...
"%EXE%" --max-bytes 4194304 --max-rounds 32 --repeats 5
if errorlevel 1 exit /b 1
echo.
echo Save output with:
echo %EXE% --max-bytes 4194304 --max-rounds 32 --repeats 5 ^> pass37_results.txt
endlocal
