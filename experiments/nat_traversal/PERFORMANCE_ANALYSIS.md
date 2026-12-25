# MatrixFlow Eight-Worker Cluster — Performance Analysis

**Latest measured run:** [#51796182311](https://github.com/pirateal/MatrixFlow/actions/runs/51796182311)  
**Repeat successful run:** [#51795551382](https://github.com/pirateal/MatrixFlow/actions/runs/51795551382)  
**Branch:** `cache-aware-matrixflow-lab`

## 1. Executive summary

The eight-worker NAT-tunnel cluster is now functional. Eight worker processes across eight GitHub-hosted runner environments registered with one gateway, received distinct matrix row partitions, computed INT8 matrix-vector products, and returned results that the gateway reconstructed and verified exactly.

The latest run passed all 12 workflow jobs, including the local protocol self-test, gateway, seven remote worker jobs, and cleanup.

The key engineering finding is that the compute kernel is now very fast compared with the distributed coordination path. For this small workload, network registration, waiting for all workers, binary task delivery, and result transport dominate the C kernel's execution time.

## 2. Workload and correctness

| Property | Measured value |
|---|---:|
| Matrix shape | 1,024 × 1,024 |
| Operation | Signed INT8 matrix-vector multiplication |
| Multiply-accumulates | 1,048,576 |
| Output elements | 1,024 |
| Workers | 8 |
| Output rows per worker | 128 |
| Matrix bytes per worker | 131,072 |
| Vector bytes per worker | 1,024 |
| Raw payload per worker | 132,096 |
| Total raw binary payload | 1,056,768 bytes |
| Total HTTP requests | 36 |
| HTTP request body bytes | 10,346 |
| HTTP response body bytes | 1,060,871 |

The gateway runner hosted Worker 0 locally. Workers 1–7 were seven separate GitHub-hosted runner jobs using remote HTTPS through the public tunnel. Thus the experiment used eight worker nodes across eight runner environments, with seven remote TLS sessions.

All eight workers registered and completed. All payload checksums and result checksums validated. The reconstructed output exactly matched the independent serial reference and had a result sum of 124.

## 3. Latest timing results

| Metric | Latest result |
|---|---:|
| Registration spread | 2,549.077 ms |
| Broadcast to last result | 490.690 ms |
| Gateway start to last result | 24,349.375 ms |
| Worker task-wait mean | 1,234.649 ms |
| Worker task-wait range | 225.160–2,647.601 ms |
| Worker registration RTT mean | 213.703 ms |
| Worker registration RTT max | 363.285 ms |
| Result POST RTT mean | 107.623 ms |
| Result POST RTT max | 312.500 ms |
| Worker total mean | 1,569.182 ms |
| Worker total max | 2,708.132 ms |

Interpretation:

- `broadcast_to_last_ack_ms` measures the interval from the final worker registration/broadcast point until the last result arrives. It is the most useful cluster-operation timing in this report.
- `gateway_elapsed_ms` starts when the gateway state is constructed, before tunnel creation and remote worker startup. It includes setup and scheduling delay; it is **not** the time required to perform the matrix operation alone.
- `task_wait_ms` includes waiting for all workers to register and for the gateway to release the task. The spread in that metric is mainly a scheduling/rendezvous effect, not matrix computation.

A repeat run (#51795551382) also passed. It recorded an 7,883 ms registration spread, 389 ms broadcast-to-last-result interval, and 5,903 ms mean task wait. The different registration/wait times show why runner queue and scheduling variation must be separated from kernel and network performance. These runs are correctness/repeatability evidence, not a controlled network benchmark.

## 4. Native kernel versus Python reference

The latest run measured both implementations on every worker, using the same matrix and vector data.

| Metric | Python reference | Native C |
|---|---:|---:|
| Mean per-worker compute | 8.987 ms | 0.135 ms |
| Fastest worker | 6.809 ms | 0.106 ms |
| Slowest worker | 14.368 ms | 0.193 ms |

The report's aggregate, work-weighted Python-to-C ratio was **66.697×**. Individual worker ratios ranged from 54.173× to 80.159×.

This is a kernel implementation comparison on the same machines. It is not a claim that the eight-worker cluster is 66.7× faster than one CPU. The matrix-vector workload is small enough that networking and scheduling outweigh the native compute time.

## 5. Transport findings

- Each of the seven remote workers established one TLS session.
- Each worker reused that connection for four HTTP requests.
- The current worker protocol uses registration, binary task poll, result submission, and a separate timing upload.
- The gateway counted 36 HTTP requests overall; 32 were the four requests from each of eight workers, with the remainder from gateway health/report checks.
- Input matrices are sent as raw signed INT8 bytes. No Base64 expansion is applied to the binary task frame.

The HTTP keep-alive/TLS reuse is already working and should be retained. Reopening TLS for each control operation would add handshake cost and more connections.

## 6. Optimization implemented next: remove the timing-only round trip

The timing upload is telemetry, not task data. It should be carried inside the result submission rather than requiring a fourth HTTP request.

The revised protocol stores these values in the existing `/v1/result` request:

- Registration RTT
- Task wait time
- Python reference compute time
- Native C compute time
- Kernel speed ratio
- Time from worker start until just before result submission
- TLS connection count
- Request count

The gateway can then mark a worker complete as soon as its result and telemetry arrive together. This reduces the worker exchange from four HTTP requests to three:

1. `POST /v1/register`
2. `GET /v1/poll-binary`
3. `POST /v1/result` (including timings)

The change removes one HTTP request and one network round trip per worker. The result POST's RTT is still printed in the worker log, but is not included in the aggregated gateway report because sending it back to the gateway would require another message.

A local eight-thread gateway test asserts 24 worker HTTP requests for eight workers (three each), correct matrix reconstruction, checksums, and protocol completion.

## 7. Further upgrades to test

### 7.1 Move payload generation out of the gateway condition lock

Currently `poll_binary` waits on the shared condition and builds each worker's matrix partition while holding that condition lock. For larger partitions, task construction can serialize the workers at dispatch time.

Pre-generate immutable row blocks before broadcast, or construct each block outside the shared lock and only update the expected checksum under lock. Benchmark the time from broadcast to last result before and after.

### 7.2 Increase useful work per network round trip

The 1,048,576-MAC workload is too small to demonstrate a distributed speedup. Sweep larger matrix payloads and operation counts, while keeping worker memory and total transfer bounded. Measure the point at which the cluster's fixed network/scheduling cost becomes a smaller fraction of total elapsed time.

Report both:
- Single-worker native C baseline.
- Eight-worker native C distributed execution, including all transfer and gateway overhead.

Only claim speedup if the second is faster end to end.

### 7.3 Adaptive partitioning

The latest C compute times range from 0.106 to 0.193 ms, roughly 1.8× between the fastest and slowest measured worker. The current fixed 128-row split is simple but not optimal for heterogeneous machines.

Use a calibration task to estimate each worker's throughput, then allocate row counts proportionally. Keep row ranges contiguous and validate every returned offset and checksum.

### 7.4 Cache shared inputs and model blocks

The same 1,024-byte vector is sent to every worker. That duplication is small here, but model weights and activations are much larger.

Introduce immutable content-addressed blocks:
- Gateway sends a block hash and size.
- Worker reports cached hashes during registration.
- Only missing blocks are transferred.
- Tasks reference block hashes and row/tensor ranges.

This is a useful route for MatrixFlow's LLM weight shards and FP4 tensor blocks.

### 7.5 Stable gateway and persistent sessions

The Quick Tunnel is a validation tool, not production infrastructure. Deploy the gateway on a persistent VM or stable managed service, then retain worker-initiated TLS sessions. Replace GitHub issue comments with a small authenticated registration/control API.

### 7.6 Scale the scheduler after the transport baseline

The current `ThreadingHTTPServer` is adequate for eight workers. Before scaling beyond this, measure thread count, memory, queue latency, and response backpressure. Consider an asyncio/gRPC or WebSocket transport only if tests show that the current keep-alive HTTP path is a bottleneck.

## 8. Current status

| Capability | Status |
|---|---|
| Eight workers behind one public tunnel gateway | Verified |
| Broadcast task and worker acknowledgements | Verified |
| INT8 matrix-vector partitioning | Verified |
| Checksummed payload and result validation | Verified |
| Distributed result equals serial reference | Verified |
| Native C kernel used by all eight workers | Verified |
| Per-worker native-vs-Python comparison | Verified |
| Per-worker persistent TLS reuse | Verified |
| Three-request worker protocol | Implemented; local test added |
| Larger workload crossover benchmark | Next |
| Adaptive partitioning | Planned |
| Content-addressed model block cache | Planned |
| Persistent stable public gateway | Not yet deployed |

## Engineering conclusion

The network architecture is now proven at eight workers. The next performance challenge is not merely adding more workers; it is increasing useful computation per byte and per round trip, reducing repeated transfer of common data, and scheduling work according to measured worker capacity.

MatrixFlow should keep its native C kernels close to the data, preserve one reusable authenticated session per worker, and make the task format reference reusable matrix/tensor blocks instead of repeatedly transferring them.


## 9. Reduced request count and authentication hardening

The worker protocol has been revised so the result POST carries the worker's timing telemetry. The worker no longer sends a separate timing-only POST. This reduces each worker from four HTTP requests to three while retaining a single reusable TLS session for each remote worker.

The updated local eight-worker protocol test passed in [run #51797727187](https://github.com/pirateal/MatrixFlow/actions/runs/51797727187). The OIDC verifier and revised local protocol tests then passed 10 tests in [run #51798660185](https://github.com/pirateal/MatrixFlow/actions/runs/51798660185).

The public rendezvous credential has also been removed. Gateway and worker jobs obtain separate GitHub Actions OIDC JWTs and the gateway checks issuer, audience, repository, repository ID, branch, workflow reference, run ID, hosted-runner environment and event. PyJWT is pinned to 2.15.1.

The first full eight-worker run of this updated authentication and transport path is [#51798769396](https://github.com/pirateal/MatrixFlow/actions/runs/51798769396). It was queued at the time of writing; no new end-to-end latency or throughput figures are claimed yet.
