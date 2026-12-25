@echo off
setlocal
cd /d "%~dp0"
set SRC=fp4_weighted_4d_codegen_modes.cpp
set OUT=pass62_windows_codegen.jsonl

where cl >nul 2>nul
if %errorlevel%==0 (
  echo Building Pass62 conservative MSVC x64...
  cl /nologo /O2 /std:c++17 /EHsc /Qvec-report:2 /FAcs /Fa:pass62_msvc_default.asm "%SRC%" /Fe:pass62_msvc_default.exe
  if errorlevel 1 exit /b 1
  echo.
  echo Building Pass62 MSVC AVX2...
  cl /nologo /O2 /arch:AVX2 /std:c++17 /EHsc /Qvec-report:2 /FAcs /Fa:pass62_msvc_avx2.asm "%SRC%" /Fe:pass62_msvc_avx2.exe
  if errorlevel 1 exit /b 1
  set MODES=msvc
) else (
  where g++ >nul 2>nul
  if %errorlevel%==0 (
    echo Building Pass62 conservative GCC...
    g++ -O3 -std=c++17 -pthread -fno-tree-vectorize -fno-tree-slp-vectorize "%SRC%" -o pass62_gcc_conservative.exe
    if errorlevel 1 exit /b 1
    echo.
    echo Building Pass62 auto-vectorized GCC...
    g++ -O3 -std=c++17 -pthread -fopt-info-vec-optimized=pass62_gcc_auto_vectorization.txt "%SRC%" -o pass62_gcc_auto.exe
    if errorlevel 1 exit /b 1
    echo.
    echo Building Pass62 GCC native...
    g++ -O3 -march=native -std=c++17 -pthread "%SRC%" -o pass62_gcc_native.exe
    if errorlevel 1 exit /b 1
    echo.
    echo Building Pass62 GCC native plus loop unrolling...
    g++ -O3 -march=native -funroll-loops -std=c++17 -pthread "%SRC%" -o pass62_gcc_native_unroll.exe
    if errorlevel 1 exit /b 1
    set MODES=gcc
  ) else (
    echo ERROR: MSVC cl.exe or MinGW-w64 g++.exe is required.
    exit /b 2
  )
)

echo.
echo ==== Pass62 scalar-oracle and exactness smoke ====
if "%MODES%"=="msvc" (
  python -c "import pathlib; assert pathlib.Path('%SRC%').exists()"
  pass62_msvc_default.exe --smoke --variant msvc_default
  if errorlevel 1 exit /b 1
  pass62_msvc_avx2.exe --smoke --variant msvc_avx2
  if errorlevel 1 exit /b 1
) else (
  python test_fp4_weighted_4d_codegen_modes.py
  if errorlevel 1 exit /b 1
)

if exist "%OUT%" del "%OUT%"
echo.
for %%S in (8 12 16 20 22 24) do (
  if "%MODES%"=="msvc" (
    echo ==== Pass62 MSVC side %%S default ====
    pass62_msvc_default.exe --tiles %%S --iterations 4 --repeats 7 --variant msvc_default >> "%OUT%"
    if errorlevel 1 exit /b 1
    echo ==== Pass62 MSVC side %%S AVX2 ====
    pass62_msvc_avx2.exe --tiles %%S --iterations 4 --repeats 7 --variant msvc_avx2 >> "%OUT%"
    if errorlevel 1 exit /b 1
  ) else (
    echo ==== Pass62 GCC side %%S conservative ====
    pass62_gcc_conservative.exe --tiles %%S --iterations 4 --repeats 7 --variant conservative >> "%OUT%"
    if errorlevel 1 exit /b 1
    echo ==== Pass62 GCC side %%S auto ====
    pass62_gcc_auto.exe --tiles %%S --iterations 4 --repeats 7 --variant auto >> "%OUT%"
    if errorlevel 1 exit /b 1
    echo ==== Pass62 GCC side %%S native ====
    pass62_gcc_native.exe --tiles %%S --iterations 4 --repeats 7 --variant native >> "%OUT%"
    if errorlevel 1 exit /b 1
    echo ==== Pass62 GCC side %%S native unroll ====
    pass62_gcc_native_unroll.exe --tiles %%S --iterations 4 --repeats 7 --variant native_unroll >> "%OUT%"
    if errorlevel 1 exit /b 1
  )
)
echo.
echo Pass62 results saved to %CD%\%OUT%
type "%OUT%"
endlocal
