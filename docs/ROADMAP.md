# Development Roadmap

## M0 — consolidate and reproduce
- Run protocol tests, native C build and VIC tests on the extracted branch.
- Inventory all imported workflows and their runner/secrets prerequisites.
- Repair the live GitHub Artifacts mailbox workflow.
- Add a single project test index and consistent run summaries.

## M1 — reliable transport substrate
- Standardize the MatrixFlow framed envelope across all workers.
- Add fragmentation/coalescing tests, strict length bounds, sequence numbers, replay rejection and explicit acknowledgements.
- Add persistent sessions, bounded queues, reconnect and checkpoint resume.
- Build a common benchmark harness for artifact, relay and direct paths.
- Keep direct TCP, relay and RDMA classes separate.

## M2 — Hardware Resource Fabric
- Normalize hardware profiles into a versioned worker capability schema.
- Register/heartbeat/deregister workers.
- Add measured CPU/cache/memory/storage/network probes and optional GPU/RDMA probes.
- Build capability-aware worker selection and a live dashboard.
- Distinguish guest-visible data from physical hardware claims.

## M3 — Open Distributed Computer
- Stabilize worker pools, task leases, result verification and immutable content-addressed memory.
- Add disk/object-store service adapters and host-local shared caching.
- Bound memory per node and per task.
- Add node drain, restart and retry fault-injection tests.

## M4 — MatrixFlow compute
- Integrate FP4/INT4 kernels, 2D/6D lattice tasks, tiled GEMM and VIC branches.
- Benchmark 1, 2, 4, 8 and 16 workers against the serial CPU reference.
- Measure data movement and cache reuse, not just arithmetic time.
- Make CUDA an optional worker capability; CPU remains the universal fallback.

## M5 — AI and media workloads
- Reproduce two-/four-peer Petals inference.
- Add identical single/2/4-peer model and token-count baselines.
- Capture per-peer block compute, activation bytes, latency and idle time.
- Complete browser-native media playback and compare HTTP/WebRTC.
- Keep MatrixFlow-native media reconstruction separate from conventional codec paths until quality and performance tests pass.

## M6 — hardware interconnects
- Continue direct TCP and QUIC reachability tests on controlled hosts.
- Qualify RoCE/RDMA only on machines sharing a configured private fabric.
- Compare transport goodput, RTT, queue pressure, CPU cost and application task throughput.
- Use TCP/relay fallback when hosts lack common RDMA reachability.
