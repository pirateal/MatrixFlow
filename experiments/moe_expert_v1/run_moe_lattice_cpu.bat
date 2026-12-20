@echo off
setlocal
cd /d "%~dp0\..\.."
echo MatrixFlow 5D Cross-Expert Lattice CPU Tests
echo.
python -m unittest -v experiments.moe_expert_v1.test_matrixflow_moe_lattice experiments.moe_expert_v1.test_matrixflow_neural_moe
if errorlevel 1 goto failed
echo.
python experiments\moe_expert_v1\benchmark_moe_lattice.py --output experiments\moe_expert_v1\moe_lattice_cpu_report.json
if errorlevel 1 goto failed
echo.
echo 5D MoE lattice CPU tests and benchmark completed.
goto end
:failed
echo.
echo One or more tests failed. Copy the errors before closing this window.
:end
echo.
pause
