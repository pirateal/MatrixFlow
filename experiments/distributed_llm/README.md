# MatrixFlow Distributed llama.cpp CPU/RAM Pilot

This manual GitHub Actions experiment uses exactly four Ubuntu hosted runners.
Worker-01 doubles as the controller and inference coordinator; workers 02-04
expose llama.cpp CPU RPC devices. It deliberately does not create a fifth
controller runner.

## What it tests

- Actual RAM, CPU count, architecture and disk space on each runner.
- Four independent runners connected through the existing authenticated
  MatrixFlow TUN/WebSocket overlay.
- One llama.cpp RPC server bound to each remote worker's private overlay IP.
- A 32B Qwen2.5 Instruct Q4_K_M GGUF model (about 19.85 GB) loaded by the
  coordinator with three remote CPU RPC devices.
- llama.cpp device discovery, model load, prompt processing and generation
  token/s.

The workflow uses the official ggml-org/llama.cpp RPC backend. With RPC enabled,
a CPU-only remote host exposes a CPU device; the main process can distribute
model weights and KV cache across local and remote devices. This is actual
distributed execution, not merely splitting a file or running four independent
inference jobs.

## Important interpretation

Four 16 GB machines provide approximately 64 GB aggregate physical RAM, not
one shared address space. The model is partitioned across llama.cpp devices.
The model file is stored on worker-01 and its tensors are transferred to the
selected local/remote device allocations during model loading.

The workflow records each runner's actual RAM. It must not claim 64 GB unless
the four inventory reports confirm that capacity. It also records the device
list and raw inference log; a successful CLI exit alone is not proof that all
remote devices received model layers.

## Network and safety

The existing MatrixFlow authenticated reverse-link overlay is reused. The
controller is hosted on worker-01, so the experiment uses four runners total.
The overlay's normal small-pilot quotas remain unchanged; this workflow opts
into explicit bounded transfer quotas for its one run.

The RPC service listens only on each worker's private overlay address and is
not intended to be exposed to the public Internet. llama.cpp documents RPC as
experimental and insecure. Use only disposable hosted runners and the
authenticated temporary tunnel.

## Run

1. Open GitHub Actions in the MatrixFlow repository.
2. Select **MatrixFlow Four-Runner Distributed llama.cpp CPU RAM Test**.
3. Choose branch `matrixflow-three-architecture-lab`.
4. Select **Run workflow**.
5. Wait for all four matrix jobs to complete.
6. Inspect the four `matrixflow-distributed-llm-*` artifacts. Worker-01 contains
   `inference.json`, `devices.txt`, `inference.log`, and controller/worker
   logs. Every worker contains its hardware inventory and worker logs.

The run downloads a roughly 20 GB public GGUF model and may take a while. It is
bounded to four runners and a 120-minute job timeout.

## Limitations

- The overlay is a central WebSocket relay, not direct peer networking or RDMA.
- TCP-over-WebSocket/TUN can add latency and limit token generation speed.
- The first benchmark tests one request and reports prompt and generation
  throughput; it is not a multi-user throughput benchmark.
- llama.cpp RPC is a proof-of-concept interface. Treat results as an experiment,
  not a production serving design.
