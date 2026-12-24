@echo off
setlocal
cd /d "%~dp0"
set SRC=fp4_weighted_4d_bounded_partition.cpp
set EXE=fp4_weighted_4d_bounded_partition.exe

where cl >nul 2>nul
if %errorlevel%==0 (
  echo Building Pass51 bounded-loop partition comparison with MSVC...
  cl /nologo /O2 /std:c++17 /EHsc "%SRC%" /Fe:"%EXE%"
  if errorlevel 1 exit /b 1
) else (
  where g++ >nul 2>nul
  if %errorlevel%==0 (
    echo Building Pass51 bounded-loop partition comparison with MinGW GCC...
    g++ -O3 -std=c++17 -pthread -fno-tree-vectorize -fno-tree-slp-vectorize "%SRC%" -o "%EXE%"
    if errorlevel 1 exit /b 1
  ) else (
    echo ERROR: MSVC cl.exe or MinGW-w64 g++.exe is required.
    exit /b 2
  )
)

echo.
echo ==== Pass51 exactness tests ====
python test_fp4_weighted_4d_bounded_partition.py
if errorlevel 1 exit /b 1

echo.
for %%S in (8 12 16 20 22 24) do (
  for %%T in (1 2 4 6 8 12) do (
    echo ==== Pass51 side %%S with %%T requested workers ====
    "%EXE%" --tiles %%S --iterations 4 --repeats 5 --threads %%T
    if errorlevel 1 exit /b 1
  )
)
endlocal
