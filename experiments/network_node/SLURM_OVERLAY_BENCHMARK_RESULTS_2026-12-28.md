# MatrixFlow Four-Node Slurm Overlay Benchmark — 2026-12-28

## Result

**PASS:** four independent GitHub-hosted Ubuntu 24.04 x86-64 runners joined the MatrixFlow IPv4 TUN overlay, registered as Slurm nodes, and completed a distributed CPU benchmark.

- Workflow run: `52252323217`
- Branch: `matrixflow-three-architecture-lab`
- Commit tested: `6cbf81cd2f193d046c00df81f2170ed8b2507e17`
- Workers: `worker-01` through `worker-04`
- Overlay addresses: `10.239.0.11` through `10.239.0.14`
- Each runner reported 4 visible logical CPUs.
- All four nodes were observed in Slurm placement.
- All benchmark result checksums matched in serial, local-parallel, and four-node modes.
- All three remote workers acknowledged completion; controller and all four worker jobs ended successfully.

## Benchmark measurements

Workload: four independent C++ compute segments, 30,000,000 iterations per segment (120,000,000 total). Three measured repetitions per mode after one warm-up. Times below are medians.

| Mode | Compute critical path | Full `srun` wall time |
|---|---:|---:|
| One task on one node (serial) | 0.366624 s | 22.846 s |
| Four tasks on one node | 0.103118 s | 0.232 s |
| Four tasks on four nodes | 0.091743 s | 7.153 s |

Derived compute-only comparisons:

- Four nodes vs serial: **3.996×**
- Four nodes vs four tasks on one node: **1.124×**

The four-node run's estimated Slurm launch/scheduling overhead was **7.061 s** (wall time minus measured compute critical path). Thus, the four-node mode improved compute critical path but did **not** improve end-to-end wall time for this small job. The measured one-node/four-task wall-time samples included one 22.554 s outlier; its median was 0.232 s.

Checksums:

- Segment 0: `7f4dc05ba8734bd2`
- Segment 1: `dc1d4b4a6ee2da2c`
- Segment 2: `37dd715c1be94c40`
- Segment 3: `f8945662e36627fa`

## Interpretation

This validates actual multi-host Slurm execution over the MatrixFlow overlay, not merely four independent local tests. It demonstrates that the controller can distribute work and collect results from four separate runner hosts.

It does **not** establish a general 4× application speedup. The 3.996× figure compares the compute critical path with a single-task serial baseline. Against a four-task single-node baseline, the gain was 1.124×. The end-to-end four-node path was slower because orchestration and launch overhead dominated this compact workload.

## Next engineering steps

1. Increase useful work per scheduled task so launch overhead is amortized; keep the first follow-up small and bounded.
2. Add repeated runs and record CPU model, cache topology, frequency, and runner host metadata alongside timings.
3. Compare task partitioning and communication costs separately from pure compute.
4. Preserve checksum validation and report both compute-only and end-to-end wall-time metrics in every benchmark.
5. Keep advertised hardware data separate from measured capabilities and verified connectivity.

## Reproduction

Run the GitHub Actions workflow **MatrixFlow Four-Node Slurm Overlay Benchmark** on branch `matrixflow-three-architecture-lab`. The run installs Slurm and MUNGE on the four disposable runners, builds `slurm_cpu_bench.cpp`, then compares one serial task, four tasks on one node, and four tasks across four nodes.
