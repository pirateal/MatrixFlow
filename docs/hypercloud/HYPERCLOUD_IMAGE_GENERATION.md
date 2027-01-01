# MatrixFlow Hypercloud image generation pilot

**Status:** Implementation and local qualification tests added on the isolated
`matrixflow-hypercloud-image-generation-v1` branch. The eight-worker remote
image run and the optional GPU diffusion run are separate qualifications; do
not call either complete until its workflow artifact exists and is verified.

## Two complementary image paths

### A. Distributed mathematical fractals (CPU Hypercloud)

The eight-worker workflow uses the existing authenticated MatrixFlow
HardwarePool, SQLite task leases, pinned-TLS reverse-link MuxTunnel, and the
existing four-active/four-standby worker pool.

- Default output: 4096 × 2304 RGB PNG.
- Workload: 256 independent 128 × 128 Mandelbrot tiles.
- Default iteration limit: 180.
- Each worker returns bounded base64-encoded 8-bit iteration-count pixels.
- The controller independently recomputes every tile before accepting it.
- The controller colourizes the verified iteration counts and assembles the
  final PNG. Image bytes are not sent as one large RPC response.
- The first eight tasks are pinned one per worker; the campaign requires all
  eight workers to contribute at least one verified tile.
- The pool returns to four active and four standby workers after the image
  campaign, before the existing failover/storage qualification continues.

This path produces a genuine numerical Mandelbrot image, not an AI
interpretation. It is useful for high-resolution mathematical art and for
measuring CPU tile throughput across x86-64 and ARM64.

### B. Stable Diffusion inference (GPU pilot)

The optional Stable Diffusion workflow runs on one dedicated self-hosted GPU
runner. The current GitHub-hosted eight-worker Ubuntu pool does not guarantee
NVIDIA GPU access, so the diffusion workflow must not be scheduled onto those
CPU workers.

The initial model is `segmind/tiny-sd`, a compact distilled text-to-image
Stable Diffusion pipeline (approximately 1.06 GB of model files, 512 × 512
training resolution, CreativeML OpenRAIL-M license). The smoke test generates
one 512 × 512 image with a fixed seed and a four-step quick inference pass.
It records the model ID, prompt, seed, inference duration, PyTorch/CUDA
versions, GPU identity, output size and SHA-256.

The model card documents use through Diffusers:
https://huggingface.co/segmind/tiny-sd

This first pilot is single-GPU inference, not distributed model parallelism.
Hypercloud CPU workers can render independent fractal tiles now; distributing
a diffusion model across machines requires a separate GPU-aware execution
contract, memory placement, model caching and inter-GPU/network transport.

## Run the eight-worker fractal campaign

The workflow is:

`.github/workflows/matrixflow-hypercloud-fractal-image.yml`

It provisions one controller, four Ubuntu x86-64 workers and four Ubuntu
ARM64 workers, then runs the image campaign over the existing authenticated
pool. Default workflow inputs produce a 4096 × 2304 (4K UHD) image with 180 iterations.
The output artifact contains:

- `matrixflow-fractal.png` — assembled RGB image;
- `matrixflow-fractal-report.json` — task verification, worker distribution,
  image dimensions, output byte count and SHA-256;
- controller and tunnel logs.

The campaign uses the existing temporary Cloudflare Quick Tunnel rendezvous
pattern solely for this ephemeral CI run. It does not introduce a new network
fabric or arbitrary shell execution.

## Run the Stable Diffusion GPU smoke test

Workflow:

`.github/workflows/matrixflow-stable-diffusion-gpu-smoke.yml`

Register a trusted Linux x86-64 self-hosted GitHub Actions runner with all of
these labels:

`self-hosted, linux, x64, gpu, matrixflow`

The runner must have an NVIDIA driver, a CUDA-enabled PyTorch installation,
and enough GPU memory for a 512 × 512 inference. The workflow installs the
Diffusers dependencies, checks that CUDA is usable, downloads the public
Tiny-SD model into the runner's temporary Hugging Face cache, generates one
image, and uploads the PNG plus a JSON report. A GPU runner is not created
automatically by this repository workflow; it must be registered and online
before dispatch.

The local script can also be run directly after installing a compatible
CUDA-enabled PyTorch build and the listed Python dependencies:

```bash
python -m pip install diffusers==0.32.2 transformers==4.49.0 accelerate==1.4.0 safetensors==0.5.3
python experiments/hypercloud/stable_diffusion_smoke.py --seed 73 --steps 4
```

Install the PyTorch build that matches the host's NVIDIA driver/CUDA support
separately. The script fails closed if CUDA is unavailable unless
`--allow-cpu` is explicitly supplied.

## Local tests

```bash
PYTHONPATH=experiments/hardware_pool:experiments/network_node \
  python -m unittest discover -s experiments/hardware_pool -p 'test_*.py' -v
python -m py_compile experiments/hypercloud/stable_diffusion_smoke.py
```

The local tests qualify tile bounds, bounded result size, independent pixel
verification and PNG assembly. They do not substitute for a successful
eight-worker remote campaign or a real GPU inference run.

### Windows NVIDIA workstation pilot

For a Windows x86-64 GPU machine, the repository also includes
`experiments/hypercloud/run_stable_diffusion_smoke.bat`. It creates an isolated
Python 3.11 virtual environment, installs CUDA-enabled PyTorch and Diffusers,
checks `nvidia-smi`/CUDA, then runs the same Tiny-SD smoke test. Run it from
the checked-out repository; it does not alter the system Python environment.

The matching optional Actions workflow is
`.github/workflows/matrixflow-stable-diffusion-windows-gpu-smoke.yml`.
Register a trusted Windows self-hosted runner with labels
`self-hosted, windows, x64, gpu, matrixflow` before using that workflow.
Only register a machine to repositories and branches you trust, because
self-hosted Actions jobs execute repository workflow code on that machine.
