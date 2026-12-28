# CPU-only PyTorch LoRA pilot

This is the next staged experiment after the eight-worker NumPy baseline. It
checks that a frozen base matrix can be adapted using trainable low-rank
matrices on a CPU-only GitHub Actions runner.

It is deliberately a small synthetic regression task, **not** an LLM or
Unsloth fine-tuning benchmark. It validates the LoRA mechanics and provides a
repeatable baseline before attempting a tiny language model.

## Run locally

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
cd experiments/unsloth_matrixflow_cpu
python torch_lora_cpu_pilot.py --steps 250
python -m pytest -q test_torch_lora_cpu_pilot.py
```

The pilot trains only the A/B adapter matrices. The base weights remain frozen.
It reports initial and final FP32 test error, then repeats inference with the
adapter tensors quantized to 16 affine levels (4 bits per value). This is not
IEEE FP4. Packed payload estimates exclude scale metadata and container
overhead.

The 16×12 full matrix has 192 parameters; rank-2 LoRA uses 56 trainable
parameters. This is a parameter-count comparison, not a measured speedup.

## Next stage

If this single-runner pilot passes, extend it to a small eight-runner
hyperparameter/seed sweep, then compare MatrixFlow lattice operations against
the PyTorch reference for numerical agreement and memory traffic.
