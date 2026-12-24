@echo off
setlocal
cd /d "%~dp0"
set SRC=fp4_weighted_4d_anf_packed_e2e.cpp
set EXE=fp4_weighted_4d_anf_packed_e2e.exe

where cl >nul 2>nul
if %errorlevel%==0 (
  echo Building Pass45 packed ANF end-to-end benchmark with MSVC...
  cl /nologo /O2 /arch:AVX2 /std:c++17 /EHsc "%SRC%" /Fe:"%EXE%"
  if errorlevel 1 exit /b 1
) else (
  where g++ >nul 2>nul
  if %errorlevel%==0 (
    echo Building Pass45 packed ANF end-to-end benchmark with MinGW GCC...
    g++ -O3 -std=c++17 -mavx2 -fno-tree-vectorize -fno-tree-slp-vectorize "%SRC%" -o "%EXE%"
    if errorlevel 1 exit /b 1
  ) else (
    echo ERROR: MSVC cl.exe or MinGW-w64 g++.exe is required.
    exit /b 2
  )
)
echo.
echo ==== Pass45 exactness smoke ====
"%EXE%" --smoke
if errorlevel 1 exit /b 1
echo.
for %%S in (8 12 16 20 22 24) do (
  echo ==== Pass45 ANF packed E2E: %%S tiles per axis ====
  "%EXE%" --tiles %%S --iterations 4 --repeats 5
  if errorlevel 1 exit /b 1
)
endlocal
