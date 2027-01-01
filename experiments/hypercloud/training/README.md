# HyperCloud × Unsloth CPU qualification

This qualification checks whether the current Unsloth package/API can be installed
and imported on CPU-only Ubuntu workers, and whether the worker's PyTorch CPU
training/checkpoint substrate functions on x86_64 and ARM64.

## Scope

- Four independent GitHub-hosted jobs: x86_64 import, x86_64 CPU substrate,
  ARM64 import, ARM64 CPU substrate.
- CUDA is explicitly rejected by the qualification script.
- The CPU substrate test runs a tiny deterministic PyTorch optimization and
  verifies a local checkpoint round-trip.
- The import test checks `unsloth.FastLanguageModel.from_pretrained`.

## Important limitation

A passing run is **not** proof that a complete Unsloth LoRA/QLoRA fine-tuning
job works on CPU, nor does it demonstrate multi-node distributed training.
The training stage intentionally tests only PyTorch CPU optimization and
checkpoint mechanics. A true Unsloth fine-tuning test requires a compatible
model/backend path and should be added only after the import stage passes on
both architectures.

## Run

The workflow is
`.github/workflows/hypercloud-unsloth-cpu.yml`. It runs on pushes to the
qualification branch and can also be started manually.

No changes are made to `main`; results remain isolated on the qualification
branch until reviewed.
