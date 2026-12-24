@echo off
setlocal
cd /d "%~dp0"
set SRC=fp4_weighted_4d_llc_residency.cpp
set EXE=fp4_weighted_4d_llc_residency.exe

where cl >nul 2>nul
if %errorlevel%==0 (
  echo Building Pass48 LLC-residency benchmark with MSVC...
  cl /nologo /O2 /std:c++17 /EHsc "%SRC%" /Fe:"%EXE%"
  if errorlevel 1 exit /b 1
) else (
  where g++ >nul 2>nul
  if %errorlevel%==0 (
    echo Building Pass48 LLC-residency benchmark with MinGW GCC...
    g++ -O3 -std=c++17 -fno-tree-vectorize -fno-tree-slp-vectorize "%SRC%" -o "%EXE%"
    if errorlevel 1 exit /b 1
  ) else (
    echo ERROR: MSVC cl.exe or MinGW-w64 g++.exe is required.
    exit /b 2
  )
)
echo.
echo ==== Pass48 exactness smoke ====
"%EXE%" --smoke
if errorlevel 1 exit /b 1
echo.
for %%S in (16 20 22 23 24 26 32 35 37 38 39 41 44 46) do (
  echo ==== Pass48 LLC working set: %%S tiles per axis ====
  "%EXE%" --tiles %%S --iterations 4 --repeats 3
  if errorlevel 1 exit /b 1
)
endlocal
