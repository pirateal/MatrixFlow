@echo off
setlocal
cd /d "%~dp0\..\.."

where nvidia-smi >nul 2>nul
if errorlevel 1 (
  echo NVIDIA-SMI was not found. Install the NVIDIA driver before continuing.
  exit /b 1
)

nvidia-smi
if not exist ".venv-hypercloud-sd\Scripts\python.exe" (
  py -3.11 -m venv .venv-hypercloud-sd
  if errorlevel 1 (
    echo Python 3.11 is required. Install it and retry.
    exit /b 1
  )
)

call ".venv-hypercloud-sd\Scripts\activate.bat"
python -m pip install --upgrade pip
python -m pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cu124
if errorlevel 1 exit /b 1
python -m pip install "diffusers==0.32.2" "transformers==4.49.0" "accelerate==1.4.0" "safetensors==0.5.3"
if errorlevel 1 exit /b 1

python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'); assert torch.cuda.is_available(), 'CUDA GPU unavailable'"
if errorlevel 1 exit /b 1

python experiments\hypercloud\stable_diffusion_smoke.py --seed 73 --steps 4 --output hypercloud-stable-diffusion.png --report hypercloud-stable-diffusion.json
if errorlevel 1 exit /b 1

echo.
echo Stable Diffusion smoke test completed.
echo Image: hypercloud-stable-diffusion.png
echo Report: hypercloud-stable-diffusion.json
endlocal
