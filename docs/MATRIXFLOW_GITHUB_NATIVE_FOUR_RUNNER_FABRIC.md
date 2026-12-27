# MatrixFlow Four-Runner GitHub-Native All-to-All Fabric

Status: implementation committed; live validation pending.

## Topology

Four independent Ubuntu 24.04 CPU jobs (A, B, C, D) execute concurrently. Each publishes one immutable artifact bundle containing three distinct directed messages, one for each other worker. Each worker waits until all three peer bundles are discoverable through the current workflow run's Actions API, downloads the bundles, and verifies its three inbound edges.

This creates a complete directed graph: 12 directed edges (six worker pairs, both directions). At 4 MiB per edge, total logical application payload is 48 MiB. Each worker publishes 12 MiB and receives 12 MiB.

## Integrity and measurements

Payloads use deterministic SHA-256 counter streams with distinct sender/receiver seeds. Each edge is checked by SHA-256 and byte-for-byte regeneration. No third-party Python package or GPU is required.

Logs report payload generation and hashing time, peer-artifact discovery time and poll count, per-edge raw bytes and SHA-256, and local read/hash time. GitHub Actions step durations provide upload and download wall-clock timings; workflow/job durations provide overall elapsed time. Artifact compressed sizes are available in the run's artifact listing.

Any derived rate must be labelled application-level artifact exchange rate, not network wire throughput. GitHub storage, compression, scheduling, and runner placement are outside the measurement boundary.

## Run plan

1. Dispatch MatrixFlow Four-Runner GitHub-Native All-to-All Fabric at 4 MiB.
2. Confirm all four jobs pass and all 12 ALL_TO_ALL_EDGE_VERIFIED records appear.
3. Repeat at 16 MiB and 64 MiB, several times each.
4. Compare publish/download step durations, peer discovery, local verification, aggregate bytes, compressed artifact sizes, and total workflow duration.

At 64 MiB per edge, each worker publishes and receives 192 MiB; the complete directed graph carries 768 MiB of logical payload.

## Limits

This is asynchronous artifact-mediated store-and-forward communication, not live TCP/QUIC streaming, direct runner-to-runner sockets, RDMA/RoCE, or shared memory. GitHub-hosted jobs are independent virtualized CPU workers; this does not establish four dedicated physical machines or their underlying network topology. The first run is a correctness and coordination milestone, not proof of high-throughput transport.
