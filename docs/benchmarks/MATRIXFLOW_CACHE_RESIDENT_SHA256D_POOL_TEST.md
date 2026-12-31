# MatrixFlow Cache-Resident SHA256d Pool Test

## Purpose

Acquire eight independent GitHub-hosted Ubuntu workers through the runner fleet (four x86-64 and four ARM64), inventory their guest-visible CPU caches, pin the SHA256d workload to one allowed CPU, and compare the architecture-native MatrixFlow bit-plane implementation with OpenSSL on each worker.

This is an initial cache-local qualification, not proof that the whole physical cache is exclusively allocated to MatrixFlow. The benchmark's hot state is small and is expected to be cache-friendly; the runner reports cache topology and the benchmark verifies exact hashes.

## Acquisition and execution

- Four independent `ubuntu-24.04` x86-64 workers.
- Four independent `ubuntu-24.04-arm` ARM64 workers.
- Each worker records `lscpu`, CPU features, and Linux sysfs cache level/type/size/sharing/line-size metadata.
- Each worker compiles the existing Bitcoin SHA256d architecture-lab implementation with `-O3 -march=native -mtune=native`.
- The process is pinned to one CPU from its allowed CPU set using `taskset`.
- Each worker runs the same 131,072-nonce workload; the benchmark compares MatrixFlow variants and OpenSSL and checks every output against the exact reference.

## Relationship to the HardwarePool

The existing MatrixFlow HardwarePool already records cache metadata and supports L3-size requirements when leasing tasks. Its current policy is four active workers plus four warm standbys, with standby promotion on active-worker loss. It is not a strict round-robin scheduler. This workflow first measures the underlying eight-runner hardware fleet independently; it does not claim to route benchmark tasks through the authenticated pool fabric.

The next stage is to feed these measured inventories into HardwarePool registration, select workers by L3 threshold/architecture, and submit cache-sized jobs through the existing authenticated pool control stream.

## Interpretation

- Compare workers only within the same architecture and against OpenSSL measured on that same worker.
- Cache capacity is not the same as cache available exclusively to this process. Other host activity and virtualization may affect results.
- CPU pinning improves locality but does not guarantee isolation from sibling activity.
- SHA256d's small per-nonce state may fit in L1/L2; a separate streaming working-set sweep is needed to identify L1/L2/L3 capacity cliffs.
- This test does not claim Bitcoin mining competitiveness or a universal MatrixFlow speedup.

## Acceptance

A worker qualifies when inventory is recorded, compilation succeeds, all MatrixFlow variants pass exact-output checks, the known genesis vector passes, and OpenSSL comparison output is present.
