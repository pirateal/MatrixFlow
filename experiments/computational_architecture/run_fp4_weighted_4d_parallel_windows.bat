@echo off
setlocal
cd /d "%~dp0"
set SRC=fp4_weighted_4d_parallel.cpp
set EXE=fp4_weighted_4d_parallel.exe

where cl >nul 2>nul
if %errorlevel%==0 (
  echo Building Pass49 persistent-worker weighted 4D kernel with MSVC...
  cl /nologo /O2 /std:c++17 /EHsc "%SRC%" /Fe:"%EXE%"
  if errorlevel 1 exit /b 1
) else (
  where g++ >nul 2>nul
  if %errorlevel%==0 (
    echo Building Pass49 persistent-worker weighted 4D kernel with MinGW GCC...
    g++ -O3 -std=c++17 -pthread -fno-tree-vectorize -fno-tree-slp-vectorize "%SRC%" -o "%EXE%"
    if errorlevel 1 exit /b 1
  ) else (
    echo ERROR: MSVC cl.exe or MinGW-w64 g++.exe is required.
    exit /b 2
  )
)
echo.
echo ==== Pass49 exactness tests ====
python test_fp4_weighted_4d_parallel.py
if errorlevel 1 exit /b 1
echo.
for %%S in (8 12 16 20 22 24) do (
  for %%T in (1 2 4 6 8 12) do (
    echo ==== Pass49 side %%S with %%T workers ====
    "%EXE%" --tiles %%S --iterations 4 --repeats 5 --threads %%T
    if errorlevel 1 exit /b 1
  )
)
endlocal
