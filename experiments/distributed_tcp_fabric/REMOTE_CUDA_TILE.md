# MatrixFlow remote CUDA tile (experimental)

This adds an explicit remote accelerator endpoint to the distributed TCP fabric.
It does **not** emulate electrical PCIe or expose the remote GPU as a native
Windows/Linux PCIe device. A client submits a batched FP32 matrix multiplication
request; the worker executes it on CUDA and returns the result.

## Worker: Windows RTX 3060 machine

Use a Python environment with a CUDA-enabled PyTorch build that matches the
installed NVIDIA driver. Confirm that `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`
prints `True` and the expected GPU before starting the service.

In Windows Command Prompt:

```bat
set MF_CUDA_TOKEN=replace-with-a-long-random-secret
set PYTHONPATH=experiments\distributed_tcp_fabric
python experiments\distributed_tcp_fabric\mf_cuda_worker.py --host 0.0.0.0 --port 8771
```

Allow TCP port 8771 only on the private network/VPN interface. The current
protocol sends its shared token over the TCP connection and does not provide
TLS. Do not expose this port directly to the public internet. The MF frame
SHA-256 protects payload integrity against accidental corruption; it is not
authentication or encryption.

## Client: Linux CPU runner or another machine

Install the repository's Python requirements for the MatrixFlow transport
module, set the same token, then run:

```bash
export MF_CUDA_TOKEN='replace-with-the-same-long-random-secret'
export PYTHONPATH=experiments/distributed_tcp_fabric
python experiments/distributed_tcp_fabric/cuda_tile_smoke.py --host GPU_WORKER_VPN_IP --size 256
```

The smoke test sends deterministic matrices, checks the returned result
against an independent CPU reference for sizes up to 512, and prints:
- CUDA device name and worker-side elapsed time;
- client-observed network round-trip time;
- output SHA-256 and whether the CPU reference check ran.

The network round-trip includes serialization, transfer, CUDA execution,
synchronization, and result transfer. It is not a raw PCIe bandwidth figure.

## Current limits

- One persistent connection per request in the smoke-test client; persistent
  multi-request sessions and concurrent CUDA streams are later optimizations.
- FP32 row-major GEMM only; maximum individual dimension is 4096 and the MF
  frame payload cap is 16 MiB, so not every shape up to that dimension fits.
- The worker deliberately fails if CUDA/PyTorch is unavailable. It never
  silently substitutes CPU work and labels it as GPU execution.
- No remote GPU memory registration, general kernel launch, multi-GPU routing,
  transparent device enumeration, or WAN encryption yet.
- The unit tests use a deterministic fake compute function to validate the
  wire protocol and arithmetic. They do not claim to exercise physical CUDA.
