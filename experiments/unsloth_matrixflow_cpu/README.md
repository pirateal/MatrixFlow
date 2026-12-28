# MatrixFlow CPU Training Lab

A short, CPU-only, eight-runner GitHub Actions experiment.

## Purpose

Establish a reproducible CPU neural-training baseline before adding PyTorch,
Hugging Face, Unsloth, or MatrixFlow-specific trainable operators.

Each runner trains the same small synthetic regression problem with a different
hidden width, learning rate, or training duration. It then evaluates the trained
weights in FP32 and after mapping each tensor to a 16-level affine lattice.

**Important:** the 16-level lattice uses codes 0..15 and is a 4-bit quantization
experiment. It is not IEEE FP4. Quantization is currently applied after training;
the optimizer and gradients remain FP32.

## Run locally

```bash
python -m pip install numpy
cd experiments/unsloth_matrixflow_cpu
python -m unittest -v
python cpu_training_lab.py --worker-id 0 --output result-0.json
```

## GitHub Actions

Run **MatrixFlow CPU Training Lab** manually with workflow_dispatch, or push a
change to this directory on `matrixflow-three-architecture-lab`.

The workflow runs:
1. A small preflight and deterministic correctness tests.
2. Eight independent CPU jobs (one configuration per job).
3. A collector that verifies all eight result files and writes summary.json.

This is parallel experimentation, not a single model receiving synchronized
gradient updates from eight machines. Artifacts preserve each worker's metrics.

## Next steps

- Add a PyTorch CPU backend and compare against this NumPy reference.
- Evaluate a tiny LoRA training workload.
- Test whether Unsloth can be used in the chosen CPU-only environment; do not
  assume its optimized GPU training path applies to CPU runners.
- Replace selected tensor operations with MatrixFlow lattice kernels and verify
  forward values and gradients against the conventional reference.
