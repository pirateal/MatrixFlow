@echo off
setlocal
cd /d "%~dp0"
set SRC=fp4_cpu_cache_benchmark.cpp
set EXE=fp4_cpu_cache_benchmark.exe

where cl >nul 2>nul
if %errorlevel%==0 (
  echo Building with MSVC...
  cl /nologo /O2 /std:c++17 /EHsc "%SRC%" /Fe:"%EXE%"
  if errorlevel 1 exit /b 1
) else (
  where g++ >nul 2>nul
  if %errorlevel%==0 (
    echo Building with MinGW GCC...
    g++ -O3 -std=c++17 "%SRC%" -o "%EXE%"
    if errorlevel 1 exit /b 1
  ) else (
    echo ERROR: MSVC cl.exe or MinGW g++.exe is required.
    echo Open an x64 Native Tools Command Prompt for Visual Studio,
    echo or install MinGW-w64 and add g++ to PATH.
    exit /b 2
  )
)
echo.
echo Running MatrixFlow Pass34 on this computer...
"%EXE%" --rounds 24 --repeats 7
if errorlevel 1 exit /b 1
echo.
echo Results are printed above. Save them with:
echo %EXE% --rounds 24 --repeats 7 ^> pass34_results.txt
endlocal
