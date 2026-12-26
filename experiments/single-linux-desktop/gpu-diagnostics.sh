#!/usr/bin/env bash
set -Eeuo pipefail
OUT="\${1:-/tmp/matrixflow-gpu-report.txt}"
{
  echo "MatrixFlow GPU / graphics interrogation"
  echo "UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "=== CPU ==="
  lscpu | grep -E '^(Architecture|CPU\\(s\\)|Model name|Thread|Core|Socket)' || true
  echo "=== PCI display and accelerator devices ==="
  lspci -nnk | grep -A4 -Ei 'VGA compatible controller|3D controller|Display controller|Processing accelerators' || true
  echo "=== NVIDIA device nodes ==="
  ls -l /dev/nvidia* 2>&1 || true
  echo "=== NVIDIA driver ==="
  if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi || true; nvidia-smi -L || true; else echo "nvidia-smi: not installed"; fi
  [ ! -r /proc/driver/nvidia/version ] || cat /proc/driver/nvidia/version
  echo "=== CUDA compiler/runtime ==="
  if command -v nvcc >/dev/null 2>&1; then nvcc --version; else echo "nvcc: not installed"; fi
  ldconfig -p 2>/dev/null | grep -E 'libcuda\\.so|libcudart\\.so' || true
  echo "=== OpenGL renderer ==="
  if command -v glxinfo >/dev/null 2>&1 && [ -n "\${DISPLAY:-}" ]; then glxinfo -B 2>&1 || true; else echo "glxinfo unavailable or DISPLAY unset"; fi
  echo "=== Python GPU libraries ==="
  python3 - <<'PY'
try:
 import torch
 print("PyTorch:", torch.__version__)
 print("torch.cuda.is_available:", torch.cuda.is_available())
 print("torch.version.cuda:", torch.version.cuda)
 if torch.cuda.is_available(): print("GPU:", torch.cuda.get_device_name(0))
except Exception as e: print("PyTorch CUDA test unavailable:", repr(e))
try:
 import cupy
 print("CuPy:", cupy.__version__)
 print("CuPy device count:", cupy.cuda.runtime.getDeviceCount())
except Exception as e: print("CuPy unavailable/runtime failed:", repr(e))
PY
  echo "=== Memory and disk ==="
  free -h
  df -h /
} | tee "$OUT"
echo "GPU report saved to $OUT"
