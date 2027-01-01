# Hypercloud Scheduler-Driven Scaling Qualification

Date: 2027-01-01  
Branch: `matrixflow-distributed-storage-model-cache-v1`  
Run: https://github.com/pirateal/MatrixFlow/actions/runs/53123189445  
Commit: `2f1b6a27206bc748f8552176ea97399bd6a26d6a`

## Result

**PASS** Eight independently hosted Ubuntu workers authenticated to the existing MatrixFlow reverse-link/Mux fabric, registered with the SQLite HardwarePool, claimed leased tasks, executed bounded Mandelbrot tiles, and returned results through the pool control stream. The controller verified every tile against an independently computed deterministic reference.

The run completed all preflight jobs, the controller job, and all eight worker jobs successfully. The controller emitted:

`MATRIXFLOW_HYPERCLOUD_POOL_SCALED_MANDELBROT_PASS`

This is the first measured 1/2/4/8-worker workload executed through the actual HardwarePool scheduler and authenticated worker transport, rather than eight independent benchmark jobs.

## Scaling results

Each stage processed the same 512×512 image (262,144 pixels), divided into 64 tiles of 64×64 pixels, with 80 maximum Mandelbrot iterations per pixel.

| Active workers | Tile tasks | Wall time | Aggregate pixels/s | Speedup vs 1 |
|---:|---:|---:|---:|---:|
| 1 | 64 | 10.9265 s | 23,991.7 | 1.00× |
| 2 | 64 | 5.4399 s | 48,189.3 | 2.01× |
| 4 | 64 | 4.2609 s | 61,523.6 | 2.57× |
| 8 | 64 | 2.0478 s | 128,013.7 | 5.34× |

Eight-worker parallel efficiency relative to ideal linear scaling is approximately 66.7%. The two-worker result slightly exceeds linear scaling, which is expected measurement variation at this workload size; do not treat it as a stable hardware characteristic.

## Task distribution evidence

The controller used HardwarePool task submissions and lease claims. An initial-worker affinity requirement was applied to each tile so that the 1/2/4/8 cohorts were controlled and every selected worker had an assigned share. Each worker still had to authenticate, register, heartbeat, claim the queued task, execute it in `WorkerRuntime`, and complete it with its lease token.

Observed completed tile distribution:

- 1 worker: 64 tiles.
- 2 workers: 32 tiles each.
- 4 workers: 16 tiles each.
- 8 workers: 8 tiles each.

All 256 tile results were checked for the expected pixel count and per-tile SHA-256 digest. No tile was accepted from a worker outside its assigned cohort.

## Implementation

- Added the default-deny `mandelbrot.tile` capability to `experiments/hardware_pool/worker.py`.
- Tile input is bounded: image dimensions, tile dimensions, coordinates and iteration count are validated. No shell, arbitrary code, filesystem or network capability is exposed to the workload.
- Added deterministic runtime tests, including out-of-bounds rejection.
- Extended `pool_fabric.py` with a benchmark phase that creates an eight-active-worker pool, submits staged work through `HardwarePool`, verifies results and records throughput.
- Added `.github/workflows/matrixflow-hypercloud-pool-scaling.yml`, with x86-64 and ARM64 preflight and eight authenticated remote workers.
- The workflow used a temporary Cloudflare Quick Tunnel only as CI rendezvous ingress. No permanent external deployment or DNS was configured.

## Interpretation and limitations

This is real distributed task execution across the worker network and scheduler, not shared-memory execution and not an FPGA benchmark. The controller and scheduler are centralized for this experiment. Affinity-constrained placement was intentional to make the worker-count comparisons reproducible; this run does not yet establish unconstrained dynamic load balancing or cache-aware placement quality.

The first four selected workers are x86-64; the eight-worker stage adds four ARM64 workers. Therefore the 8-worker result is a heterogeneous x86+ARM result, not a pure same-architecture scaling curve. Hosted runner hardware can vary between allocations.

The timing includes task submission, control-plane polling, lease/dispatch, remote execution and result collection. It is an end-to-end scheduler-mediated throughput measurement. The fixed workload is moderate and the results should be repeated with larger tiles, repeated runs and a longer sustained interval before drawing conclusions about stable scaling.

The previous eight-worker pool/storage swarm separately verified active/standby promotion, task recovery after worker loss, replicated object storage and SHA-verified replica retrieval:
https://github.com/pirateal/MatrixFlow/actions/runs/53122252066

## Follow-up failure analysis and corrections

Follow-up run 53123403960 attempted to add unconstrained placement after the controlled scaling stages. It failed in the four-worker stage and did not produce an unconstrained result.

The controller log establishes one deterministic lifecycle defect: all eight worker Mux sessions closed at approximately 180 seconds after ALL_WORKERS_READY, while the benchmark was allowed to wait up to 240 seconds. BridgeController.handle_client had a fixed done.wait(180); when that handler returned, the socketserver closed its connection. This made a valid longer benchmark impossible. The handler now waits for the controller's explicit shutdown event after the worker cohort forms.

The same run also recorded one worker session (pool-worker-3) closing early, before its affinity-assigned four-worker tasks could be claimed. The logs do not establish why that individual transport closed, so it is treated as a transient worker loss rather than attributed to a specific Cloudflare or runner fault. The scheduler had a second recovery gap: unclaimed tasks with initial_worker_id remained pinned forever even after the target worker became offline. The pool now honors affinity while the target is healthy, then allows only an explicitly configured fallback set to claim its queued tasks after the target is offline or its heartbeat expires.

A regression test covers both sides of this rule: a healthy affinity target cannot have its work stolen, and an approved fallback can claim the task after the target becomes stale. The benchmark records any affinity fallback and actual workers used, rather than silently presenting a degraded stage as a clean worker-count result.

Corrections committed on this branch:
- 9d738e1 — keep formed controller sessions alive until explicit shutdown.
- 42c25df — allow bounded fallback for queued tasks whose affinity target is offline.
- 15bfb43 — add scheduler affinity-fallback regression test.
- 457a898 — integrate fallback accounting into the scaling benchmark.

The corrected qualification has been triggered, but its workflow result is not yet verified. The original 1/2/4/8 PASS above remains the only confirmed scaling result; follow-up run 53123403960 is a failure and no unconstrained placement result is claimed.

## Corrected rerun: controlled and unconstrained scheduling

**PASS** Run 53124326333 completed successfully on the corrected code: https://github.com/pirateal/MatrixFlow/actions/runs/53124326333. Both x86-64 and ARM64 preflight jobs passed; the controller and all eight authenticated worker jobs completed successfully. The controller emitted MATRIXFLOW_HYPERCLOUD_POOL_SCALED_MANDELBROT_PASS.

The same 512×512 image and 64 deterministic 64×64 tiles were processed at each stage. Results from this allocation:

| Workers requested | Workers used | Wall time | Aggregate pixels/s | Speedup vs 1 |
|---:|---:|---:|---:|---:|
| 1 | 1 | 16.184 s | 16,197.6 | 1.00× |
| 2 | 2 | 8.289 s | 31,624.6 | 1.95× |
| 4 | 4 | 4.069 s | 64,431.2 | 3.98× |
| 8 | 8 | 2.022 s | 129,648.7 | 8.00× |
| 8, unconstrained scheduler | 8 | 1.793 s | 146,231.5 | 9.03× |

The unconstrained scheduler distributed the 64 tiles as follows: worker-1 6, worker-2 7, worker-3 9, worker-4 8, worker-5 6, worker-6 12, worker-7 9, worker-8 7. All outputs passed independent SHA-256 and pixel-count validation. No affinity fallback was needed in this run.

The unconstrained stage was about 12.8% faster than the affinity-constrained eight-worker stage in this single allocation. This is an observation, not evidence that unpinned placement is generally faster; runner CPU/cache differences, task ordering and measurement noise need repeated trials. The 8-worker stage is heterogeneous x86-64 + ARM64, not a same-architecture scaling curve.

After this successful run, shutdown logs exposed a protocol race: an in-flight PING could provoke a PONG after local shutdown began, potentially interrupting the reader before it consumed SHUTDOWN_ACK. The Mux implementation suppresses PONG once closing starts and allows the final SHUTDOWN_ACK during simultaneous close. Socket-pair regression coverage exercises the simultaneous-close case.

**PASS** Run 53125098624 validates the scheduler and Mux shutdown tests on the then-current branch head 3a6c388443a82219e7d7a9cd39162bc1e3bc1c2a: https://github.com/pirateal/MatrixFlow/actions/runs/53125098624. Both architecture preflights, controller, and all eight workers passed. The controller produced all four controlled-stage records and the unconstrained-stage record:

| Workers requested | Workers used | Wall time | Aggregate pixels/s | Speedup vs 1 |
|---:|---:|---:|---:|---:|
| 1 | 1 | 8.455 s | 31,003.6 | 1.00× |
| 2 | 2 | 4.608 s | 56,891.7 | 1.83× |
| 4 | 4 | 3.515 s | 74,568.6 | 2.41× |
| 8 | 8 | 1.840 s | 142,438.6 | 4.59× |
| 8, unconstrained scheduler | 8 | 1.399 s | 187,335.4 | 6.04× |

The unconstrained distribution was worker-1 10, worker-2 9, worker-3 6, worker-4 9, worker-5 8, worker-6 8, worker-7 8, worker-8 6. Every tile passed SHA-256 and pixel-count verification. The unpinned stage was 24.0% faster than the affinity-constrained eight-worker stage in this allocation; this is not a stable placement advantage claim. The eight-worker set remains heterogeneous x86-64 + ARM64.

A further logging cleanup classifies a socket EOF caused by our own graceful shutdown as MUX_PEER_CLOSED_DURING_SHUTDOWN rather than MUX_READ_ERROR. Unexpected non-shutdown EOFs and other reader exceptions remain errors.

The first test for this classification exposed a mismatch: the Mux layer reports its closed-state exception as "multiplexed transport closed", not the lower-level "peer closed" string. Both x86 and ARM preflight jobs caught the mismatch in run 53126168941. The predicate and regression test were corrected to cover the actual Mux exception.

**PASS — current shutdown/logging correction.** Run 53126343011 completed on commit 14a030cfbcc0937e9ec3b26079ad5b09b1c25c4f: https://github.com/pirateal/MatrixFlow/actions/runs/53126343011. Both architecture preflights, controller, and all eight workers passed. The focused expected-peer-close test passed on x86 and ARM, and the controller emitted MATRIXFLOW_HYPERCLOUD_POOL_SCALED_MANDELBROT_PASS.

Latest repeated allocation:

| Workers requested | Workers used | Wall time | Aggregate pixels/s | Speedup vs 1 |
|---:|---:|---:|---:|---:|
| 1 | 1 | 17.918 s | 14,629.9 | 1.00× |
| 2 | 2 | 9.456 s | 27,723.7 | 1.90× |
| 4 | 4 | 4.599 s | 56,994.5 | 3.90× |
| 8 | 8 | 2.256 s | 116,197.1 | 7.95× |
| 8, unconstrained scheduler | 8 | 1.140 s | 230,019.2 | 15.72× |

The unconstrained distribution was worker-1 3, worker-2 5, worker-3 9, worker-4 7, worker-5 11, worker-6 9, worker-7 7, worker-8 13. All 320 outputs across the four controlled stages and unconstrained stage were independently checked by digest and pixel count. The very large apparent speedup in the unpinned stage is one short-run observation and must not be interpreted as a stable scaling factor. Hosted-runner contention and heterogeneous x86/ARM allocation cause substantial baseline variation; use repeated trials and medians for comparisons.

The same revision also passed the eight-worker distributed storage swarm: https://github.com/pirateal/MatrixFlow/actions/runs/53126343001, and distributed storage foundation tests: https://github.com/pirateal/MatrixFlow/actions/runs/53126343161.

## Next qualification steps

1. Repeat 1/2/4/8 runs with larger tile sizes, multiple trials, and median/spread reporting.
2. Add a controlled worker-loss injection during a pinned scaling stage and measure bounded affinity fallback and lease recovery.
3. Add CPU/cache-aware requirements and compare x86/ARM worker selection using measured cache inventory.
4. Measure authenticated Mux inter-worker bidirectional latency, sustained throughput, and payload integrity separately from task scheduling.
5. Verify durable object archive restoration after the entire ephemeral runner cohort has terminated.
