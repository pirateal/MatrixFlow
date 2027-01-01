# MatrixFlow Friends Showcase

A CPU-first, browser-based hybrid showcase for explaining MatrixFlow to visitors.

## Run locally

From the repository root:

```bash
python experiments/showcase/server.py
```

On Windows, double-click `experiments/showcase/run_showcase.bat`. Alternatively run the command above. Open http://127.0.0.1:8765. No package installation, CUDA, GPU, or external service is required.

## Included interactive labs

- **Computing Universe:** presentation overview. The orbit graphic is decorative; worker counts are not fabricated.
- **FP4 Fabric:** all 16 two-input Boolean functions represented as 4-bit truth-table descriptors, plus a half-adder truth table (XOR descriptor 6, AND descriptor 8).
- **Distributed Lab:** a real CPU Mandelbrot workload divided into tiles and processed by asynchronous browser tasks. This is local browser parallel work, not remote MatrixFlow worker execution.
- **Cache Lab:** compares sequential and tiled loop orderings with matching checksums. Browser timings are illustrative only; use native repeated benchmarks and hardware counters for performance claims.
- **AI Lab:** displays only supplied status and does not launch models.

## Optional read-only status adapter

Set `MATRIXFLOW_SHOWCASE_STATUS_FILE` to a JSON file exported by a trusted MatrixFlow controller, then start the server. Supported shape:

```json
{
  "workers": [
    {"id": "worker-01", "architecture": "x86_64", "state": "ready", "cpu_percent": 12.5},
    {"id": "worker-02", "architecture": "aarch64", "state": "busy", "cpu_percent": 76}
  ],
  "ai_runtime": {"summary": "2 local CPU models available"}
}
```

The adapter is read-only and sanitizes displayed fields. It does not infer worker health, execute jobs, expose credentials, or open a network listener beyond localhost. A controller exporter still needs to be connected and validated before the dashboard can claim live remote status.

## Scope and claims

This is a presentation surface, not a replacement for MatrixFlow's runtime, scheduler, worker protocol, or benchmark suite. It deliberately separates validated project capabilities from local browser demonstrations. CPU-first; no CUDA path is used.


Smoke validation is automated by `.github/workflows/matrixflow-friends-showcase.yml` on showcase changes.
