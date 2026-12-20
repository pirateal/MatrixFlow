@echo off
setlocal
cd /d "%~dp0\..\.."
echo MatrixFlow 4D Tensor Lattice CPU tests and OLMoE-shaped benchmark
echo.
python -m unittest -v experiments.moe_expert_v1.test_matrixflow_tensor_lattice experiments.moe_expert_v1.test_matrixflow_neural_lattice
if errorlevel 1 goto failed
echo.
python experiments\moe_expert_v1\benchmark_tensor_lattice.py --smoke --output experiments\moe_expert_v1\tensor_lattice_cpu_report.json
if errorlevel 1 goto failed
echo.
echo CPU test and benchmark completed.
goto end
:failed
echo.
echo One or more tests failed. Keep this window open and copy the error output.
:end
echo.
pause
