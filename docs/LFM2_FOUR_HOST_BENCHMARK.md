# MatrixFlow LFM2 Four-Host Benchmark

Branch: `matrixflow-lfm2-four-host-benchmark-v1`

This experiment compares one-host inference, four independent replicas, and one larger model using four remote CPU RPC workers. It uses five Ubuntu 24.04 GitHub-hosted runners: four compute workers and one dedicated controller.

## Model and test layout

- Model family: Liquid AI LFM2-24B-A2B MoE (24B total parameters; approximately 2B active per token).
- Local baseline and replica model: Q4_K_M, approximately 14.4 GB.
- Distributed capacity model: Q8_0, approximately 25.4 GB.
- Model source: https://huggingface.co/LiquidAI/LFM2-24B-A2B-GGUF
- Inference engine: pinned llama.cpp CPU + RPC build.
- Runner 0: single-host baseline and one replica.
- Runners 0–3: independent Q4 replicas and CPU RPC services.
- Runner 4: control plane, secure rendezvous, tunnel monitor, and distributed inference coordinator.

Test A is the one-host baseline. Test B runs four complete Q4 replicas concurrently; the sum of their token rates is aggregate independent-request throughput, not one request becoming four times faster. Test C attempts one Q8 model over four remote RPC devices and is primarily a capacity test.

## Secure internal transport

Each worker's llama.cpp RPC listener is bound to `127.0.0.1:50052`. A per-run Chisel identity, unique worker credentials, pinned server fingerprint, and Pinggy raw-TCP ingress establish authenticated encrypted reverse tunnels. The controller's reverse-forward ports are loopback-only. No RPC listener is exposed directly to the public internet.

The controller records a TCP reachability time series for all four reverse-forward ports. A TCP listener being reachable is only a tunnel-level check; it does not prove that the remote RPC process is healthy or that it received model tensors. The workflow now also requests llama.cpp's RPC device inventory before downloading the large model.

## Evidence from run 52691916776

Run: https://github.com/pirateal/MatrixFlow/actions/runs/52691916776

- All four Chisel reverse tunnels connected, and the controller reported four tunnel endpoints ready.
- The Q8_0 file downloaded completely: 25,351,965,984 bytes (23.611 GiB) in 350.01 seconds. SHA-256: `d73bdefc2180b34eb5fec15c9ffa8cec0c2f61d5bc501e2f5de2f3b2e7664293`.
- The coordinator's llama-server then aborted with return code `-6`.
- Its log reported `send failed` and `Remote RPC server crashed or returned malformed response` from `ggml-rpc.cpp`.
- The captured worker memory samples showed worker 0's RPC process growing to about 2.25 GiB RSS, while workers 1–3 stayed near 10 MiB. The coordinator still had about 12.5 GiB of memory available near the end of the run.
- The tunnel monitor showed the reverse-forward listeners remained reachable until the coordinator process failed. Some worker Chisel logs later recorded timeouts dialing their local RPC service.

Interpretation: the run did not prove distributed inference. It did prove that Pinggy/Chisel rendezvous and all four reverse-forward listeners came up. The immediate failure was during llama.cpp RPC tensor transfer, not during the 23.6 GiB download. The exact remote process failure remains to be confirmed from richer per-worker RPC logs.

## Diagnostic changes

The next attempt:
- Uses llama.cpp row-split placement with equal tensor-split weights to force tensors across the four remote CPU RPC devices. This is a capacity-first diagnostic and may increase inter-node communication.
- Captures llama.cpp's remote RPC device inventory before downloading Q8_0.
- Raises llama.cpp client verbosity and records each worker's actual RPC server log and memory samples as artifacts.
- Runs a local four-node storage-codec test before the long model benchmark.
- Does not report a pass unless inference completes and every worker provides graph-execution evidence.

## Distributed storage prototype: 3+1 XOR

The repository now includes `runner-rpc/mf_raid4.py` and tests in `runner-rpc/test_mf_raid4.py`. This prototype stripes three data chunks plus one XOR parity chunk across four node roots. It validates checksums and can reconstruct any one missing node's shard for each stripe.

With four 100 GB disks, this layout offers about 300 GB usable before filesystem/metadata overhead and tolerates one node failure. A simple 2-copy mirror would offer about 200 GB usable and tolerate one copy loss. A pure four-way stripe could expose close to 400 GB but has no redundancy. The prototype currently tests the layout on four local directories; it is not yet a network-mounted filesystem or a production storage service.

Important GitHub Actions limitation: hosted runner disks are ephemeral and are destroyed when the job ends. A shared 400 GB pool across separate workflow runs requires persistent self-hosted workers or external storage nodes. Within a single five-runner job, the prototype can test placement and recovery, but it cannot make ephemeral runner disks persistent.

## What counts as success

A distributed inference pass requires:
1. Four authenticated reverse tunnels and four actual RPC devices in the device inventory.
2. Q8_0 model loading without RPC aborts.
3. Verified graph execution on all four worker RPC servers.
4. A completed response with prompt/completion timing.
5. Saved logs, memory traces, tunnel telemetry, and model checksum.

No workflow validation emails are configured. Changes remain on this experiment branch; nothing is merged to `main`.


### Network shard-store implementation

The storage prototype now also includes:
- `runner-rpc/mf_storage_node.py`: authenticated HTTP shard endpoint with a per-run bearer token, strict shard-key validation, bounded request size, checksum validation, and atomic writes.
- `runner-rpc/mf_raid4_network.py`: coordinator-side 3+1 XOR striping and reconstruction over four node endpoints.
- `runner-rpc/test_mf_storage_network.py`: loopback HTTP integration test covering round-trip reads and recovery with each of the four nodes unavailable in turn.

The network service is intended to bind to loopback on each worker and be reached through the existing authenticated Chisel reverse tunnels. The integration test has been committed but still needs a GitHub runner result. It is not yet wired into the long model benchmark or presented as a production filesystem.
