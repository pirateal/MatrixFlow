@echo off
setlocal
cd /d "%~dp0"
set SRC=fp4_weighted_4d_packed_amortization.cpp
set EXE=fp4_weighted_4d_packed_amortization.exe

where cl >nul 2>nul
if %errorlevel%==0 (
  echo Building Pass38 weighted 4D packed amortization with MSVC AVX2...
  cl /nologo /O2 /arch:AVX2 /std:c++17 /EHsc "%SRC%" /Fe:"%EXE%"
  if errorlevel 1 exit /b 1
) else (
  where g++ >nul 2>nul
  if %errorlevel%==0 (
    echo Building Pass38 weighted 4D packed amortization with MinGW GCC AVX2...
    g++ -O3 -std=c++17 -mavx2 -fno-tree-vectorize -fno-tree-slp-vectorize "%SRC%" -o "%EXE%"
    if errorlevel 1 exit /b 1
  ) else (
    echo ERROR: MSVC cl.exe or MinGW-w64 g++.exe is required.
    exit /b 2
  )
)
echo.
for %%S in (8 12 16 20 22 24) do (
  echo ==== Pass38 weighted 4D lattice: %%S tiles per axis ====
  "%EXE%" --tiles %%S --iterations 4 --repeats 3
  if errorlevel 1 exit /b 1
)
echo.
echo Save output by redirecting each command or run a single size, e.g.:
echo %EXE% --tiles 16 --iterations 4 --repeats 3 ^> pass38_tiles16.txt
endlocal
