@echo off
setlocal
cd /d "%~dp0"
set SRC=fp4_same_operation_cache_compare.cpp
set EXE=fp4_same_operation_cache_compare.exe

where cl >nul 2>nul
if %errorlevel%==0 (
  echo Building Pass35 with MSVC AVX2...
  cl /nologo /O2 /arch:AVX2 /Qvec- /std:c++17 /EHsc "%SRC%" /Fe:"%EXE%"
  if errorlevel 1 exit /b 1
) else (
  where g++ >nul 2>nul
  if %errorlevel%==0 (
    echo Building Pass35 with MinGW GCC AVX2...
    g++ -O3 -std=c++17 -mavx2 -fno-tree-vectorize -fno-tree-slp-vectorize "%SRC%" -o "%EXE%"
    if errorlevel 1 exit /b 1
  ) else (
    echo ERROR: MSVC cl.exe or MinGW g++.exe is required.
    echo Open an x64 Native Tools Command Prompt for Visual Studio,
    echo or install MinGW-w64 and add g++ to PATH.
    exit /b 2
  )
)
echo.
echo Running same-operation MatrixFlow Pass35 on this computer...
"%EXE%" --rounds 4 --repeats 5
if errorlevel 1 exit /b 1
echo.
echo Save the full output with:
echo %EXE% --rounds 4 --repeats 5 ^> pass35_results.txt
endlocal
