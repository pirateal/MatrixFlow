# HyperCloud Gemma 3 1B Four-Worker Qualification

The workflow `.github/workflows/matrixflow-hypercloud-distributed-gemma3.yml`
uses four Ubuntu 24.04 hosted runners and the existing MatrixFlow authenticated
TUN/WebSocket overlay. Worker 01 is both coordinator and local inference device;
workers 02–04 expose private-address llama.cpp CPU RPC devices.

Model under test: `bartowski/google_gemma-3-1b-it-GGUF`, file
`google_gemma-3-1b-it-Q4_K_M.gguf`, pinned to Hugging Face revision
`116f76234503685a98f572982177b11d44ec8ff1`. The model card reports an
approximately 806 MB artifact and identifies the Gemma 3 1B instruction model.
See https://huggingface.co/bartowski/google_gemma-3-1b-it-GGUF.

The first run establishes distributed RPC execution and records runner
inventory, model digest, device enumeration, prompt/decode rates and raw logs.
A subsequent comparison run uses `run_comparison.py` to execute the same
prompt locally on worker 01 and with remote RPC devices, then reports the
decode-throughput ratio. Do not interpret a completed RPC request as evidence
of speedup: compare the measured rate against the local baseline.

Required evidence:
- all four worker jobs complete and upload their runner-report artifacts;
- authenticated overlay reaches the four-node all-to-all check;
- three remote RPC endpoints accept private overlay connections;
- llama.cpp device enumeration identifies RPC devices;
- inference completes and the generation token rate is parsed from the raw log;
- model SHA-256, exact pinned revision, runner hardware and memory are retained.

The RPC backend is experimental and documented as insecure by llama.cpp.
Only use disposable hosted runners and the private authenticated overlay; never
bind RPC services to public interfaces. The benchmark is a research experiment,
not a production serving deployment.
