@echo off
setlocal
cd /d "%~dp0"
set SRC=fp4_weighted_4d_reuse_buffers.cpp
set EXE=fp4_weighted_4d_reuse_buffers.exe

where cl >nul 2>nul
if %errorlevel%==0 (
  echo Building Pass39 reusable-buffer weighted 4D kernel with MSVC...
  cl /nologo /O2 /std:c++17 /EHsc "%SRC%" /Fe:"%EXE%"
  if errorlevel 1 exit /b 1
) else (
  where g++ >nul 2>nul
  if %errorlevel%==0 (
    echo Building Pass39 reusable-buffer weighted 4D kernel with MinGW GCC...
    g++ -O3 -std=c++17 -fno-tree-vectorize -fno-tree-slp-vectorize "%SRC%" -o "%EXE%"
    if errorlevel 1 exit /b 1
  ) else (
    echo ERROR: MSVC cl.exe or MinGW-w64 g++.exe is required.
    exit /b 2
  )
)
echo.
echo ==== Pass39 correctness smoke test ====
"%EXE%" --smoke
if errorlevel 1 exit /b 1
echo.
for %%S in (8 12 16 20 22 24) do (
  echo ==== Pass39 weighted 4D lattice: %%S tiles per axis ====
  "%EXE%" --tiles %%S --iterations 4 --repeats 5
  if errorlevel 1 exit /b 1
)
echo.
echo Save the output with:
echo %EXE% --tiles 16 --iterations 4 --repeats 5 ^> pass39_tiles16.txt
endlocal
