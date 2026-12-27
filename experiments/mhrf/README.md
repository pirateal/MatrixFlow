# MatrixFlow Hardware Resource Fabric (MHRF)

## Phase 1: 144-candidate hardware discovery

This experiment adds a resource inventory layer beside the existing
mf-drp-direct-4096 homogeneous-worker packet experiment. It does not replace
the existing coordinator, packet format, admission gate or exact GEMM verifier.

The first discovery sample is split across:

- 72 ubuntu-24.04 x86-64 hosted runner allocations.
- 72 ubuntu-24.04-arm ARM64 hosted runner allocations.

Candidate numbers repeat across the two runner labels; the unique worker key
is runner-label plus candidate-id. Jobs are fresh hosted runner allocations,
not reusable machines. The goal is to compare the guest-visible resource
profiles supplied by the two architecture pools.

## Collected capabilities

| Resource | Inventory | Measurement |
|---|---|---|
| CPU | architecture, model, vendor, visible cores/threads, sockets, instruction features | portable integer-kernel iterations/s |
| Cache | deduplicated sysfs cache instances, level, type, capacity, shared CPU list, line size, associativity | guest-visible L2/L3 totals |
| RAM | total/available RAM, swap, NUMA node CPU/memory layout | same 64 MiB read/write working-set benchmark |
| Storage | lsblk, filesystems, mounts, workspace/root capacity and free space | bounded 16 MiB sequential temporary-file write + read |
| Network | visible interfaces, MTU, link state/speed where exposed, route, visible InfiniBand/RDMA devices | TCP 443 connect latency to GitHub endpoints and one external HTTPS download |
| Accelerators | nvidia-smi and lspci output where available | inventory only; no GPU benchmark in Phase 1 |

The worker probe is unprivileged and does not install packages or alter host
configuration. On ARM64, CPU model and visible core topology are recovered from
lscpu when procfs omits those fields. Missing measurements remain null or carry
an error; they are not converted to zero.

## Run locally

~~~bash
g++ -O3 -std=c++17 -march=native -Wall -Wextra -Wpedantic \
  experiments/mhrf/bench.cpp -o mhrf_bench
python3 experiments/mhrf/probe.py self-test
python3 experiments/mhrf/test_mhrf.py
python3 experiments/mhrf/probe.py collect \
  --candidate 0 \
  --runner-label local-linux \
  --benchmark ./mhrf_bench \
  --download-url https://raw.githubusercontent.com/pirateal/MatrixFlow/mf-avx2-communication-unit/Architecture.png \
  --output out/profile.json \
  --raw-output out/host.txt
python3 experiments/mhrf/aggregate.py --input out --output report
~~~

## Workflow output

The Phase 1 workflow uploads one immutable artifact per candidate. The aggregator
produces MHRF_PHASE1_DISCOVERY.md, hardware-capabilities.csv and
hardware-inventory.json as the mhrf-phase1-discovery-report artifact.

## Measurement boundaries

GitHub-hosted runner jobs execute in isolated, ephemeral VMs. This project
records what the guest can see and what bounded tests measure. A guest-visible
CPU model, socket count, L3 cache or block-device name does not prove physical
host placement, exclusive cache ownership, physical socket topology, dedicated
NIC bandwidth or direct worker-to-worker reachability.

The network test in Phase 1 measures runner egress to GitHub services only. It
does not claim RDMA, RoCE, NVLink-like connectivity or peer-to-peer bandwidth.
Those require a later controlled worker/coordinator transfer experiment using
the established MatrixFlow binary packet protocol.

The disk benchmark is a small temporary sequential I/O test. Read throughput
can still be influenced by page cache. It is not evidence that a runner's
ephemeral disk is persistent across jobs. Important checkpoints and datasets
must live in separately managed persistent storage.

## Phase 2: RDMA provider and two-worker qualification

See [MHRF Phase 2 — direct two-worker RDMA qualification](MHRF_PHASE2_RDMA.md).
The phase installs rdma-core/perftest, checks MANA and Mellanox userspace
providers, then attempts a real RDMA-CM RDMA WRITE between independent workers.
The Cloudflare rendezvous path carries metadata only and is never counted as
RDMA data transport.

## Next stages

1. Complete RDMA provider and two-worker qualification for MANA and Mellanox.
2. Add a live capability registry with heartbeat, expiry and worker lifecycle.
3. Verify direct RDMA/RoCE where a compatible private fabric exists; preserve
   TCP/QUIC relay fallback for arbitrary networks.
4. Add distributed memory and storage placement policies.
5. Add a locality-aware scheduler and compare scaling against the 4-worker
   exact-result baseline.


## Phase 2 pair sampling

The RDMA qualification workflow samples four independent server/client pairs
per architecture (x86-64 and ARM64). Each pair has its own broker slot. A worker
is eligible only when the userspace provider opened the HCA, a usable RoCE GID
was queried through libibverbs, and the GID-associated netdev has a private IPv4
address. A local RDMA link without those requirements is not selected.
