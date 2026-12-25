@echo off
setlocal
cd /d "%~dp0"
set SRC=fp4_weighted_4d_codegen_modes.cpp
set OUT=pass63_windows.jsonl

where cl >nul 2>nul
if %errorlevel%==0 (
  echo Building Pass63 MSVC default...
  cl /nologo /O2 /std:c++17 /EHsc "%SRC%" /Fe:pass63_default.exe
  if errorlevel 1 exit /b 1
  echo Building Pass63 MSVC with vectorizer disabled...
  cl /nologo /O2 /Qvec- /std:c++17 /EHsc "%SRC%" /Fe:pass63_no_vectorizer.exe
  if errorlevel 1 exit /b 1
  set MODES=msvc
) else (
  where g++ >nul 2>nul
  if %errorlevel%==0 (
    echo Building Pass63 GCC default...
    g++ -O3 -std=c++17 -pthread "%SRC%" -o pass63_default.exe
    if errorlevel 1 exit /b 1
    echo Building Pass63 GCC without loop vectorization...
    g++ -O3 -fno-tree-vectorize -std=c++17 -pthread "%SRC%" -o pass63_no_loop_vectorize.exe
    if errorlevel 1 exit /b 1
    echo Building Pass63 GCC without SLP vectorization...
    g++ -O3 -fno-tree-slp-vectorize -std=c++17 -pthread "%SRC%" -o pass63_no_slp_vectorize.exe
    if errorlevel 1 exit /b 1
    echo Building Pass63 GCC without either vectorizer...
    g++ -O3 -fno-tree-vectorize -fno-tree-slp-vectorize -std=c++17 -pthread "%SRC%" -o pass63_no_vectorization.exe
    if errorlevel 1 exit /b 1
    set MODES=gcc
  ) else (
    echo ERROR: MSVC cl.exe or MinGW-w64 g++.exe is required.
    exit /b 2
  )
)

echo ==== Pass63 exactness smoke ====
if "%MODES%"=="msvc" (
  pass63_default.exe --smoke --variant msvc_default
  if errorlevel 1 exit /b 1
  pass63_no_vectorizer.exe --smoke --variant msvc_no_vectorizer
  if errorlevel 1 exit /b 1
) else (
  python test_fp4_weighted_4d_codegen_modes.py
  if errorlevel 1 exit /b 1
)

if exist "%OUT%" del "%OUT%"
for %%S in (8 12 16 20 22 24) do (
  if "%MODES%"=="msvc" (
    pass63_default.exe --tiles %%S --iterations 4 --repeats 7 --variant msvc_default >> "%OUT%"
    if errorlevel 1 exit /b 1
    pass63_no_vectorizer.exe --tiles %%S --iterations 4 --repeats 7 --variant msvc_no_vectorizer >> "%OUT%"
    if errorlevel 1 exit /b 1
  ) else (
    for %%M in (default no_loop_vectorize no_slp_vectorize no_vectorization) do (
      pass63_%%M.exe --tiles %%S --iterations 4 --repeats 7 --variant %%M >> "%OUT%"
      if errorlevel 1 exit /b 1
    )
  )
)
echo Pass63 results saved to %CD%\%OUT%
type "%OUT%"
endlocal
