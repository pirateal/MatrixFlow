@echo off
setlocal
cd /d "%~dp0"
set SRC=fp4_weighted_4d_cache_blocking.cpp
set EXE=fp4_weighted_4d_cache_blocking.exe
set OUT=pass53_windows_cache_blocking.jsonl

where cl >nul 2>nul
if %errorlevel%==0 (
  echo Building Pass53 cache-blocking benchmark with MSVC...
  cl /nologo /O2 /std:c++17 /EHsc "%SRC%" /Fe:"%EXE%"
  if errorlevel 1 exit /b 1
) else (
  where g++ >nul 2>nul
  if %errorlevel%==0 (
    echo Building Pass53 cache-blocking benchmark with MinGW GCC...
    g++ -O3 -std=c++17 -pthread -fno-tree-vectorize -fno-tree-slp-vectorize "%SRC%" -o "%EXE%"
    if errorlevel 1 exit /b 1
  ) else (
    echo ERROR: MSVC cl.exe or MinGW-w64 g++.exe is required.
    exit /b 2
  )
)

echo.
echo ==== Pass53 scalar-oracle and block-shape tests ====
python test_fp4_weighted_4d_cache_blocking.py
if errorlevel 1 exit /b 1

if exist "%OUT%" del "%OUT%"
echo.
for %%S in (8 12 16 20 22 24) do (
  echo ==== Pass53 cache blocking, lattice side %%S ====
  "%EXE%" --tiles %%S --iterations 4 --repeats 7 >> "%OUT%"
  if errorlevel 1 exit /b 1
)
echo.
echo Results saved to %CD%\%OUT%
type "%OUT%"
endlocal
