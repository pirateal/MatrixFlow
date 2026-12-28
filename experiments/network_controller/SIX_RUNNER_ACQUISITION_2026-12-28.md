# Six-runner acquisition survey

Workflow: [MatrixFlow Six-Runner Hardware Acquisition and Cache Survey](https://github.com/pirateal/MatrixFlow/actions/runs/52264193649)  
Date: 2026-12-28  
Result: **6/6 candidate jobs completed successfully**

The workflow launched three Ubuntu x86-64 candidates and three Ubuntu ARM64 candidates in parallel. Values below come from the live runner's `/proc` and `/sys` cache topology, not vendor specifications.

| Candidate | Architecture | CPU model | Logical CPUs | RAM reported | Shared L3 |
|---|---|---|---:|---:|---:|
| candidate-01 | x86-64 | AMD EPYC 7763 64-Core Processor | 4 | 15.61 GiB | 32 MiB |
| candidate-02 | x86-64 | Intel Xeon 6975P-C | 4 | 15.33 GiB | **480 MiB** |
| candidate-03 | x86-64 | AMD EPYC 9V45 96-Core Processor | 4 | 15.61 GiB | 32 MiB |
| candidate-04 | ARM64 | Neoverse-N2 | 4 | 15.61 GiB | 128 MiB |
| candidate-05 | ARM64 | Neoverse-N2 | 4 | 15.61 GiB | 128 MiB |
| candidate-06 | ARM64 | Neoverse-V3 | 4 | 15.59 GiB | 96 MiB |

## Interpretation

- candidate-02 is the only host in this six-run sample to exceed the 280 MiB shared-L3 target. Its measured L3 is 480 MiB (491,520 KiB), shared across logical CPUs 0–3.
- candidate-04 is the first cross-architecture communication partner to try: Neoverse-N2, 128 MiB L3, approximately 15.6 GiB RAM.
- candidate-05 is an equivalent ARM CPU/cache class in this sample.
- candidate-06 has the newer Neoverse-V3 core and 96 MiB L3.
- The cache size is a per-host property. Two hosts do not combine their L3 caches into one coherent shared cache; distributed model partitions still incur network communication.

## Bounded probes and caveats

- All six runners completed the 128 MiB temporary disk-write probe.
- The 5 MB HTTPS download samples ranged from approximately 47.1 to 64.2 MB/s. This is a short endpoint sample, not a sustained network-throughput benchmark.
- The original OpenSSL SHA-256 command timed out on all six runners. Those CPU hash results are **invalid/unmeasured**, not zero performance. The probe needs a narrower command and a longer timeout before we use it for selection.
- The inventory records each runner's hardware during that job. GitHub-hosted runners are ephemeral: the six machines are not reserved or kept alive after the workflow. A later workflow allocation may receive a different host, so every communication/inference run must record its own actual cache and CPU topology.

## Selected communication pair

- Machine A: x86-64, target class candidate-02 (480 MiB L3).
- Machine B: ARM64, target class candidate-04 (Neoverse-N2, 128 MiB L3).

The two-runner workflow records the actual hardware again because runner labels do not guarantee the same underlying CPU model on later allocations.

## Next acceptance gates

1. Authenticated MVTCP TUN endpoint on each host.
2. OpenSSH bound only to Machine B's virtual overlay IP.
3. SCP 64 KiB A→B and B→A with host-key verification and SHA-256 equality.
4. Sixteen 1 KiB UDP request/reply datagrams with latency measurements.
5. Four parallel 64 KiB TCP streams, byte-exact echo and per-stream SHA-256 verification.
6. Only after these pass, proceed to the two-worker Petals/model inference experiment.
