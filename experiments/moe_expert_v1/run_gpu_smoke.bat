@echo off
setlocal
cd /d "%~dp0\..\.."
python experiments\moe_expert_v1\run_olmoe_expert.py --smoke --device cuda
if errorlevel 1 echo MatrixFlow CUDA smoke test failed. Check PyTorch CUDA installation.
pause
