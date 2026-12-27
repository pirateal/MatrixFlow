# MatrixFlow Directional Communication and Computational Amplification Test Programme

Date: 2026-12-27
Status: research and validation plan
Scope: two- and four-worker CPU systems, relay-first GitHub-hosted runners, later native LAN/RDMA-capable machines.

## Executive direction

MatrixFlow should be evaluated as more than a byte-transfer library. The target is a communication fabric that coordinates bounded work, moves compact structured data, overlaps transfer with computation, and reconstructs results exactly.

The next phase must separate four claims:

1. **Connectivity:** two independent processes can establish and maintain a path.
2. **Transport performance:** bytes and framed messages move efficiently in each direction.
3. **Useful distributed computation:** every worker performs verified work and contributes to the final answer.
4. **System-level advantage:** MatrixFlow improves end-to-end latency, throughput, memory traffic, or resource utilization against a fair baseline.

A successful connection proves only claim 1. A high MB/s number alone proves neither claim 3 nor claim 4.

## Existing MatrixFlow work discovered

### Directional adaptive credit fabric

The main-branch workflow `.github/workflows/matrixflow-directional-adaptive-credit.yml` builds and tests the native C transport, starts a coordinator, exposes it through a temporary Pinggy TCP relay, and starts an independent worker on another runner. Its source checkout is branch `matrixflow-two-runner-fabric-v2`.

Relevant implementation files:

- `experiments/distributed_tcp_fabric/mf_tcp_protocol.py`
- `experiments/distributed_tcp_fabric/mf_tcp_native.c`
- `experiments/distributed_tcp_fabric/mf_directional_credit.py`
- `experiments/distributed_tcp_fabric/test_mf_directional_credit.py`
- `experiments/distributed_tcp_fabric/mf_directional_adaptive_coordinator.py`
- `experiments/distributed_tcp_fabric/mf_directional_adaptive_worker.py`

The adaptive controller currently uses an initial in-flight window of 16, bounded between 8 and 128. It uses smoothed/minimum RTT and worker slab occupancy; stable conditions add credits gradually, while repeated congestion signals reduce the window multiplicatively. The coordinator sends 512 tasks, each carrying 32,768 FP4 nodes (packed two nodes per byte), and validates each returned transform exactly. The worker has four CPU compute threads and bounded reusable memory slots.

This is a meaningful full-duplex design: task transmission and result reception overlap, while the worker has separate receive/compute/result-send stages. However, the current controller is primarily a single task-window controller informed by round-trip time and worker occupancy. It does not yet independently control uplink and downlink credit windows, and the workflow source alone is not proof of a measured performance win. A successful live run with logs and artifacts is required.

### Plain TCP control

`experiments/distributed_tcp_fabric/plain_tcp_fp4_coordinator.py` and `plain_tcp_fp4_worker.py` form a standard-library Python TCP baseline with a fixed 64-task window. It uses the same nominal task count and node count as the adaptive experiment, verifies task identity and exact FP4 output, and records RTT and worker compute time. This is the right control for the native MatrixFlow transport, provided both are run through the same relay endpoint class and with equivalent payloads.

### Existing distributed compute and memory work

The repository also contains two-worker distributed GEMM, 2D tiled GEMM, DLME worker-local tile caching, and DLME sharded dependency distribution. These establish exact partitioning, checksums, tile ownership and reconstruction using independent runner jobs. Their current artifact-based handoff is staged control-plane transfer, not a live streaming transport, and the documentation correctly avoids claiming speedup from those results.

### Existing four-peer inference

The earlier four-peer Petals run reported complete model-block coverage across four peers and successful token generation. Treat it as evidence that a relay-based multi-peer inference route can function, not yet as proof of faster inference. A same-model, same-token-count single-worker comparison and per-peer transfer/compute timings are still required.

## Test programme

### T0 — correctness and protocol hardening

Before performance tests, exercise the framing and worker protocol:

- Fragment every header and payload into deliberately irregular TCP writes.
- Coalesce multiple frames into one write.
- Test zero-length, minimum, maximum permitted, and oversized payloads.
- Test truncated header, truncated payload, invalid magic/version, wrong peer ID, invalid sequence, duplicate result, replayed task, and checksum mismatch.
- Test clean shutdown, peer reset, timeout, and reconnect.
- Assert exactly-once task accounting, bounded queues, and no leaked in-flight credits.
- Fuzz the Python and native C decoders with the same generated corpus; require matching accept/reject decisions.

Pass criteria: no crash or hang; malformed frames are rejected; valid frames reconstruct byte-for-byte; sequence and task ownership are exact.

### T1 — directional throughput matrix

Run the same deterministic payload in four modes:

1. A to B only.
2. B to A only.
3. A to B and B to A simultaneously.
4. Bidirectional transfer while both peers perform a fixed compute workload.

Sweep payloads from 256 B, 1 KiB, 4 KiB, 16 KiB, 64 KiB, 256 KiB, to 1 MiB; also sweep message batch sizes 1, 4, 16, 64. Use a fixed-duration run and multiple repetitions.

Record separately for each direction:

- application goodput (payload bytes/s), not just socket bytes/s;
- messages/s and completed tasks/s;
- connect/setup time and first-byte latency;
- RTT p50/p90/p95/p99, jitter, and timeout count;
- queue depth, in-flight tasks, backpressure wait time;
- CPU time and CPU utilization per peer;
- bytes sent/received and checksum failures.

Pass criteria: exact payload integrity and sequence accounting in both directions; no queue growth without bound; both directions make progress under simultaneous load. Report asymmetry rather than hiding it in one aggregate MB/s number.

### T2 — transport and implementation controls

Use identical payloads, task IDs, worker computation, relay path and run duration to compare:

- Python standard-library TCP baseline;
- MatrixFlow Python framing;
- MatrixFlow native C framing;
- MatrixFlow native C with frame batching;
- fixed 64-credit window;
- adaptive 8–128-credit window.

Keep the relay provider and runner classes constant within each comparison. Repeat in a second independent session to estimate run-to-run variance. Add loopback-only runs to isolate serialization and CPU costs from WAN/relay costs.

Pass criteria: all implementations produce the same verified outputs. Performance conclusions require repeated paired runs and confidence intervals or at least medians and ranges.

### T3 — independent directional flow control

Extend the current single task window into independently measured per-direction/per-peer flow control:

- Downlink credits govern task or activation dispatch.
- Uplink credits govern result or activation return.
- Worker memory-slot occupancy bounds receive and compute queues.
- Separate RTT/queue telemetry per peer and direction.
- A global memory budget prevents the sum of per-peer windows exceeding the host's slab budget.

Compare fixed windows against the existing AIMD controller and a two-controller directional AIMD variant. Use asymmetric conditions: constrain A-to-B bandwidth while leaving B-to-A unconstrained, then reverse; add delay and jitter separately; saturate the worker CPU separately.

Pass criteria: the uncongested direction retains useful throughput when the opposite direction is constrained; windows converge without oscillation; memory remains bounded; useful completed work increases or stays stable without correctness loss.

### T4 — topology and multi-peer communication

Use the same framed task and exact-result protocol to compare:

- two-peer full duplex;
- four-peer coordinator/star topology;
- four-peer ring forwarding;
- four-peer fan-out / fan-in;
- four-peer peer-to-peer sharded exchange.

Measure per-link bytes, hop count, relay circuits, end-to-end completion latency, coordinator CPU load, peer idle time, and work contribution. Verify each task is processed exactly once unless replication is an explicit fault-tolerance test.

Pass criteria: every peer contributes assigned work; no hidden single-worker execution; all partials are reassembled exactly; bottlenecks and topology overhead are reported per peer.

### T5 — FP4 and lattice representation as a communication advantage

Compare identical logical values represented as:

- one byte per node;
- packed FP4 (two 4-bit nodes per byte);
- MatrixFlow framed packed FP4;
- candidate lattice/tile representation with an exact decoder.

Measure encoded bytes, encode/decode CPU time, memory bandwidth, transport goodput, and end-to-end time. Include random, structured, sparse, repeated and adversarial node patterns. Do not assume a lattice representation compresses arbitrary data: report expansion as well as reduction.

Pass criteria: lossless round-trip for every test vector; the byte reduction is measured against the actual baseline representation; total encode + transfer + decode time improves for at least one documented workload before calling it an optimization.

### T6 — distributed compute and memory

Build on the existing DLME and tiled-GEMM tests:

- compare replicated full operands against dependency-only sharding;
- compare cold cache against repeated multi-operation warm cache;
- vary tile sizes 8, 16, 32, 64 and worker count 1, 2, 4;
- measure bytes moved per useful MAC, cache hit rate, evictions, worker idle time and aggregation cost;
- add a live-streaming transport variant only after the transport tests are stable.

Pass criteria: exact equality against serial reference; complete tile ownership; no missing or duplicated work; publish total end-to-end time including transfer, preparation and aggregation, alongside compute-only time.

### T7 — distributed inference

For the existing Petals/LLM work, capture for every generated token:

- per-peer layer/block assignment and proof of execution;
- activation bytes per direction;
- transfer and compute time per block;
- peer queue wait and idle time;
- token latency p50/p95 and steady-state tokens/s;
- model, revision, precision, context length and generated-token count.

Compare one worker, two workers and four workers on the same model/configuration. Also compare an intentionally unbalanced partition with a balanced one.

Pass criteria: identical model/configuration and prompt; all assigned blocks verified; quality/output sanity checks; end-to-end token speed improves or the trade-off is explicitly quantified. If adding workers slows generation, use the timings to identify whether the cause is communication, partitioning, CPU contention, or model imbalance.

## Experimental controls and reporting rules

- Record actual runner CPU model, logical/physical cores, RAM, OS, kernel, network path and relay provider. Do not treat advertised runner capacity as measured hardware.
- Separate loopback, direct peer, relay, and artifact-service paths. Never label relay or artifact transport as direct peer-to-peer.
- Use warm-up runs and at least five measured repetitions for benchmark comparisons where practical.
- Pin input seeds and workload sizes. Store raw JSON results as artifacts.
- Report median, p95 and range; do not select only the best run.
- Separate payload goodput from framing overhead and total link bytes.
- Separate worker compute time from transfer, queue wait, orchestration and aggregation.
- Include a single-worker baseline. More workers are not automatically faster.
- Keep secrets out of logs/artifacts and make public relay endpoints ephemeral and authenticated.

## Recommended execution order

1. Run the existing directional adaptive-credit workflow and preserve its raw logs/artifacts.
2. Run the paired plain-TCP baseline through the same relay and compare the same workload.
3. Add one-way A→B, one-way B→A and simultaneous full-duplex modes with independent directional counters.
4. Add asymmetric bandwidth/delay and worker CPU saturation tests.
5. Extend to four-peer star and ring topologies.
6. Only then tune the scheduler and integrate the transport into DLME and inference.

## Main research hypothesis

MatrixFlow's strongest near-term advantage may not be raw link speed. It may be **more useful computation per byte moved**: compact FP4 tiles, bounded in-flight work, reusable worker-local lattice memory, and adaptive scheduling that overlaps communication with computation. The experiments above are designed to falsify or confirm that hypothesis with exact reconstruction and honest end-to-end measurements.
