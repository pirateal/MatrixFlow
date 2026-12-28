# Six-runner hardware survey — 2026-12-28

Workflow: [MatrixFlow Six-Runner Hardware Acquisition and Cache Survey](https://github.com/pirateal/MatrixFlow/actions/runs/52268802811)  
Branch: `cache-aware-matrixflow-lab`

## Summary

All six inventory jobs completed successfully after correcting the workflow's missing checkout step. The pool contained three x86-64 and three ARM64 GitHub-hosted Linux runners. The most significant result was a repeat sighting of the Intel Xeon 6975P-C with a measured 480 MiB shared L3 cache.

The runners are ephemeral. The six candidate jobs have already exited, so these exact machines cannot be carried into a later workflow. A follow-on pool workflow must keep candidate jobs alive while a coordinator ranks their inventory and selects two, then run the model experiment inside those same candidate jobs.

## Candidate inventory

| Candidate | Architecture | CPU model | Visible vCPU | RAM total | L3 cache | 5 MB download |
|---|---|---|---:|---:|---:|---:|
| candidate-01 | x86-64 | AMD EPYC 9V45 | 4 | 15.6 GiB | 32 MiB | 69.3 MB/s |
| candidate-02 | x86-64 | Intel Xeon 6975P-C | 4 | 15.3 GiB | **480 MiB** | 60.0 MB/s |
| candidate-03 | x86-64 | AMD EPYC 7763 | 4 | 15.6 GiB | 32 MiB | 45.8 MB/s |
| candidate-04 | ARM64 | Neoverse-N2 | 4 | 15.6 GiB | 128 MiB | 41.4 MB/s |
| candidate-05 | ARM64 | Neoverse-V3 | 4 | 15.6 GiB | 96 MiB | 77.7 MB/s |
| candidate-06 | ARM64 | Neoverse-N2 | 4 | 15.6 GiB | 128 MiB | 72.0 MB/s |

All candidates reported approximately 14.5–14.7 GiB MemAvailable. L3 is the cache visible to the runner's four-CPU VM and is deduplicated by shared CPU list; it is not a claim about the entire physical host's cache.

## Network observations

Median TCP connection time to the Petals bootstrap endpoint (bootstrap1.petals.dev:31337):

| Candidate | Median connect |
|---|---:|
| candidate-01 | 111.65 ms |
| candidate-02 | 93.80 ms |
| candidate-03 | 130.02 ms |
| candidate-04 | 129.59 ms |
| candidate-05 | 92.41 ms |
| candidate-06 | 94.03 ms |

These are TCP connection setup times from one short probe, not sustained throughput or Petals RPC latency. Cloudflare and GitHub connection timings are also in each candidate's JSON artifact.

## Selection recommendation

For the next same-runner experiment, select:

1. **candidate-02 — Intel Xeon 6975P-C, 480 MiB L3** as the primary worker/gateway.
2. **candidate-06 — ARM64 Neoverse-N2, 128 MiB L3** as the second worker.

This pair maximizes the measured cache footprint while retaining an ARM64 peer. candidate-05 is a credible alternate ARM choice because it had the fastest measured 5 MB download and a slightly faster bootstrap connect time; candidate-06 wins the cache tie-break.

## Probe limitation

The OpenSSL `speed -seconds 2 sha256` subprocess exceeded its 10-second wrapper timeout on all six candidates. Its SHA-256 performance values are therefore unavailable and were not used for ranking. Replace that probe with a fixed-size, single-pass SHA-256 file benchmark in the next revision.

## Engineering consequence

The next workflow should not finish the inventory jobs and then launch a second workflow. It must hold the six candidate jobs alive, publish their measured JSON, let a coordinator select the top two, and continue the selected candidates into the two-node Petals experiment without reallocating runners. This preserves the actual hardware identity across discovery, selection, and inference.
