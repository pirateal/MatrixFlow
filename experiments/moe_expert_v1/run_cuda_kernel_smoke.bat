@echo off
setlocal
cd /d "%~dp0\..\.."
echo MatrixFlow INT4 CUDA GEMV synthetic benchmark
echo.
python experiments\moe_expert_v1\benchmark_cuda_gemv.py --smoke --output experiments\moe_expert_v1\cuda_kernel_report.json
if errorlevel 1 (
    echo.
    echo Benchmark failed. Check that PyTorch CUDA and CuPy are installed.
)
echo.
pause
