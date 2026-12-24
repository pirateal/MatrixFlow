@echo off
setlocal
cd /d "%~dp0"
set SRC=fp4_weighted_4d_precomputed_coefficients.cpp
set EXE=fp4_weighted_4d_precomputed_coefficients.exe

where cl >nul 2>nul
if %errorlevel%==0 (
  echo Building Pass47 coefficient-table benchmark with MSVC...
  cl /nologo /O2 /std:c++17 /EHsc "%SRC%" /Fe:"%EXE%"
  if errorlevel 1 exit /b 1
) else (
  where g++ >nul 2>nul
  if %errorlevel%==0 (
    echo Building Pass47 coefficient-table benchmark with MinGW GCC...
    g++ -O3 -std=c++17 -fno-tree-vectorize -fno-tree-slp-vectorize "%SRC%" -o "%EXE%"
    if errorlevel 1 exit /b 1
  ) else (
    echo ERROR: MSVC cl.exe or MinGW-w64 g++.exe is required.
    exit /b 2
  )
)
echo.
echo ==== Pass47 exactness smoke ====
"%EXE%" --smoke
if errorlevel 1 exit /b 1
"%EXE%" --tiles 3 --iterations 3 --repeats 3
if errorlevel 1 exit /b 1
echo.
for %%S in (8 12 16 20 22 24) do (
  echo ==== Pass47 coefficient table: %%S tiles per axis ====
  "%EXE%" --tiles %%S --iterations 4 --repeats 5
  if errorlevel 1 exit /b 1
)
endlocal
