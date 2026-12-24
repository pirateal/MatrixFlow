@echo off
setlocal
cd /d "%~dp0"
set SRC=fp4_transpose_cache_benchmark.cpp
set BASE=fp4_same_operation_cache_compare.cpp
set EXE=fp4_transpose_cache_benchmark.exe

where cl >nul 2>nul
if %errorlevel%==0 (
  echo Building Pass36 with MSVC AVX2...
  cl /nologo /O2 /arch:AVX2 /std:c++17 /EHsc "%SRC%" /Fe:"%EXE%"
  if errorlevel 1 exit /b 1
) else (
  where g++ >nul 2>nul
  if %errorlevel%==0 (
    echo Building Pass36 with MinGW GCC AVX2...
    g++ -O3 -std=c++17 -mavx2 -fno-tree-vectorize -fno-tree-slp-vectorize "%SRC%" -o "%EXE%"
    if errorlevel 1 exit /b 1
  ) else (
    echo ERROR: MSVC cl.exe or MinGW-w64 g++.exe is required.
    exit /b 2
  )
)
echo.
echo Running Pass36 conversion benchmark on this computer...
"%EXE%" --rounds 4 --repeats 3
if errorlevel 1 exit /b 1
echo.
echo Save output with:
echo %EXE% --rounds 4 --repeats 3 ^> pass36_results.txt
endlocal
