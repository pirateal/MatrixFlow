# MatrixFlow KVM Distributed Earthquake ETL

**Branch:** \`matrixflow-kvm-ephemeral-earthquake-batch-v1\`  
**Qualified workflow run:** [53292112820](https://github.com/pirateal/MatrixFlow/actions/runs/53292112820)  
**Workflow:** \`.github/workflows/matrixflow-kvm-earthquake-batch.yml\`  
**Worker/coordinator implementation:** \`experiments/hypercloud/kvm_batch/earthquake_batch.py\`

## Purpose

Demonstrate a complete ephemeral server-farm lifecycle using real external data:

1. Fetch and checksum the live USGS all-earthquakes/past-month GeoJSON feed.
2. Launch four Ubuntu Server 24.04 full-system QEMU/KVM guests.
3. Configure a private guest LAN using four QEMU TAP interfaces and a Linux bridge.
4. Run one coordinator guest and three independent TCP worker services.
5. Transfer disjoint event shards to the workers, calculate independent analytics, and return summaries.
6. Verify worker identity, task identity, input SHA-256, result SHA-256, exact event coverage, and a distributed reduction against a full coordinator-side reference calculation.
7. Copy the result package back to the host, upload it as a GitHub Actions artifact, gracefully power off all four guests, and remove the bridge.

## Topology

| Guest | Role | Address | Allocation |
|---|---|---|---|
| node-0 | Coordinator | \`10.204.0.10\` | 1 vCPU, 1 GiB |
| node-1 | Worker 1 | \`10.204.0.11\` | 1 vCPU, 1 GiB |
| node-2 | Worker 2 | \`10.204.0.12\` | 1 vCPU, 1 GiB |
| node-3 | Worker 3 | \`10.204.0.13\` | 1 vCPU, 1 GiB |

The guests run on one Ubuntu 24.04 GitHub-hosted KVM host for this qualification. The bridge is private to the job. No guest service is exposed publicly, and the test does not depend on Tailscale.

The worker processes use Python's standard-library TCP server on port 9340. The coordinator sends a request to each worker and receives the response over the same connection. SSH and SCP are used for authenticated host-to-guest provisioning and result collection.

## Workload

Input: USGS GeoJSON feed  
\`https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_month.geojson\`

Each event is normalized into fixed-point integer fields for magnitude, depth, coordinates, and timestamp. One incomplete feature is skipped. The coordinator partitions the accepted records across three workers and runs each shard concurrently.

Each worker calculates magnitude, depth, time and 10-degree geographic-grid histograms, tsunami and felt-report totals, magnitude sum, and its top-20 event candidates. The coordinator merges the summaries and independently calculates the same aggregate over the complete input. A successful result requires exact equality between the distributed reduction and the full reference.

## Qualified result

Workflow run [53292112820](https://github.com/pirateal/MatrixFlow/actions/runs/53292112820) completed successfully on 2027-01-02.

- Four Ubuntu Server 24.04 guests booted and became reachable over the private LAN.
- Three worker servers started and processed their own shard.
- Accepted events: **9,727** from **9,728** source features; one incomplete feature was skipped.
- Worker partition sizes: **3,243**, **3,242**, and **3,242** events.
- Every worker input and result digest verified.
- Event partition coverage was exact: no gaps or overlaps.
- Distributed reduce matched the independent full-data reference exactly.
- Mean magnitude in this feed snapshot: **1.8119**.
- Largest event in this feed snapshot: **M 7.1**, east of Hokkaido, Japan.
- Tsunami-flagged events: **7**; felt reports: **22,236**.
- Controller-observed dispatch/worker-response elapsed time: **0.163386 seconds**. This is a small workload timing, not a performance comparison against separate physical machines.
- All four QEMU processes exited after guest poweroff.
- The private bridge and TAP interfaces were removed.
- The result artifact uploaded successfully: [matrixflow-kvm-earthquake-etl](https://github.com/pirateal/MatrixFlow/actions/runs/53292112820/artifacts/18462698229).

## Stored outputs

The 30-day GitHub Actions artifact contains:

- \`usgs-all-month.geojson\` — exact input snapshot.
- \`summary.json\` — aggregate, worker metadata, digests and validation.
- \`top-events.csv\` — top event records.
- \`grid-hotspots.csv\` — geographic grid-cell counts.
- \`magnitude-histogram.csv\` — magnitude distribution.
- \`report.html\` — human-readable report.
- \`manifest.json\` — output SHA-256 values and validation status.
- \`controller.log\`, \`worker-1.log\` through \`worker-3.log\`, and four guest serial logs.
- \`lifecycle.json\` — final four-guest graceful-shutdown and bridge-removal evidence.

## What this proves — and what it does not

This is an end-to-end proof that MatrixFlow's KVM environment can provision isolated Linux servers, establish guest-to-guest networking, distribute real data, execute parallel work, validate and collect results, persist the output after the guests stop, and clean up the virtual infrastructure.

All four guests share one hosted physical machine. This does not prove four independent physical hosts, cross-host networking, production TLS/MuxTunnel security, scheduler failover, or a performance advantage at larger scale. The worker TCP service is intentionally isolated on the ephemeral private bridge; it is not a public listener.

## Next engineering step

Integrate this workload with the persistent HyperCloud controller, authenticated MatrixFlow transport, and durable task/result queues. Then repeat it across separate KVM hosts or the mixed x86-64/ARM64 pool, preserving the same exact-result checks and lifecycle evidence.
