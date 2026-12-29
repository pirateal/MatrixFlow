# MatrixFlow Warm Compute Pool

Status: design and qualification plan; no provider has been purchased or reserved.

## Objective

Reduce GitHub Actions queue delays by maintaining a small pool of already-provisioned compute hosts. The host remains online and warm; a clean, one-job runner environment is created on demand. This separates machine acquisition/startup latency from project execution latency.

GitHub-hosted runners remain useful for ordinary CI and as overflow capacity. Persistent service hosts are a separate capacity tier and must not be mistaken for permanently reserved GitHub-hosted runners.

## Scheduling priorities

Rank a host using measured properties, not CPU brand alone:

1. Usable last-level cache (LLC/L3), cache sharing topology and NUMA locality. Cache capacity is the primary placement tier.
2. MatrixFlow workload throughput using the same benchmark on each architecture, used to rank workers within a cache tier.
3. Memory bandwidth and capacity.
4. Core/thread count and sustained all-core frequency.
5. Network latency/bandwidth to the controller and other workers.
6. Cost per hour, warm-idle cost, provisioning delay and regional availability.

Architecture coverage is mandatory: AMD64/x86-64, Intel x86-64 and ARM64. Keep at least one baseline worker of each architecture when the budget permits. A fast CPU with a poor MatrixFlow score should not outrank a slower CPU with better measured cache-local throughput.

## Cache-first candidate targets

- Initial qualification threshold: at least 256 MiB L3/LLC per socket.
- High-priority target: 480 MiB or more.
- Research frontier: AMD EPYC 9004/9005 X-series 3D V-Cache processors. AMD lists EPYC 9684X at 1,152 MB L3 and EPYC 9384X / 9184X at 768 MB L3. These are processor specifications, not a guarantee that a cloud provider offers the exact SKU or exposes the full cache to a VM.
- A currently listed dedicated-server example is Cherry Servers' EPYC 9274F: 24 cores, 256 MB L3, 384 GB DDR5 configuration and a displayed $1.341/hour or $782.73/month price. This is a reference point only, not a purchase recommendation; availability and price can change.
- OVHcloud's Australian bare-metal catalogue lists AMD and Intel offerings and Sydney availability for some configurations. Confirm the exact CPU SKU and L3 topology before considering an order.

A dual-socket machine must be evaluated per socket and per NUMA node. Do not simply add all cache figures and assume a single process can access them with uniform latency. For a multi-chiplet CPU, record which cores share each LLC domain.

## Warm-pool lifecycle

1. Inventory: provision candidate hosts only after an explicit budget decision.
2. Qualification: run the hardware probe and MatrixFlow cache/throughput suite; record a signed machine profile.
3. Standby: keep the host reachable through the private MatrixFlow network, but do not leave a GitHub runner process with long-lived secrets.
4. Dispatch: a controller requests capacity by architecture, memory, cache tier and workload labels.
5. Job isolation: start a fresh VM/container or equivalent clean execution environment for each job; register a GitHub ephemeral runner or use a supported runner scale-set integration.
6. Completion: export logs/results, destroy the job environment, rotate credentials and return the clean host to standby.
7. Health: heartbeat, thermal/throttle checks, disk-space checks and periodic benchmark drift detection.
8. Scale down: release or power down idle capacity when warm-idle cost exceeds the saved queue time.

GitHub recommends ephemeral self-hosted runners for autoscaling and documents runner scale-set integration. Persistent registered runners can receive work unexpectedly during shutdown and retain state between jobs; avoid using them as the security boundary.

## Security boundaries

- Dedicated service account and narrowly scoped GitHub registration credentials; short-lived registration tokens only.
- No repository write token, Cloudflare account secret, SSH private key or model-provider key baked into the base image.
- One job per ephemeral runner; wipe its workspace and credentials after completion.
- Restrict inbound access to the private MatrixFlow control plane; outbound HTTPS to the required GitHub endpoints.
- Do not let agent jobs execute unrestricted host commands. Use disposable VM/container isolation, resource limits, command allowlists and auditable task leases.
- Keep the BBS controller, AI administrator and untrusted compute workers in separate trust zones.
- Preserve job logs and machine profiles outside the ephemeral worker.

## Qualification data

Every worker advertises a machine profile with:
- CPU vendor, exact model, architecture, microcode if available.
- Logical/physical core count, SMT, sockets, NUMA nodes.
- L1/L2/L3 cache sizes and cache-sharing domains.
- SIMD/ISA flags (for example AVX2, AVX-512, NEON/SVE) without assuming cross-architecture equivalence.
- RAM capacity, memory channels/speed if detectable.
- OS/kernel, compiler and MatrixFlow build identifiers.
- MatrixFlow benchmark results: scalar baseline, cache-blocked, fused-tile and multidimensional-lattice cases.
- Network RTT/throughput to controller and peers.
- Provisioning time, warm-idle cost, active cost and availability region.

The inventory probe in `experiments/matrix_bbs/compute_probe.py` captures the portable host facts available from Linux sysfs and procfs. Benchmark scores must be added by the MatrixFlow qualification workflow, not guessed from model names. `experiments/matrix_bbs/worker_pool.py` stores authenticated worker profiles and chooses a fresh, healthy worker by cache tier first, then measured score, latency and cost. The BBS exposes `POST /api/v1/workers/register`, `POST /api/v1/workers/heartbeat`, admin-only `GET /api/v1/workers`, and admin-only `POST /api/v1/workers/select`. Capacity can be selected and reserved in one transaction through admin-only `POST /api/v1/workers/dispatch`, which chooses the cache-first eligible worker and returns a lease; `POST /api/v1/workers/reserve` reserves a specifically named worker. Both enforce max concurrent jobs atomically. The worker renews or releases its lease through `POST /api/v1/workers/leases/{lease_id}/renew` and `/release`; only the owning worker and matching lease token can do so. Expired leases are reclaimed during reservation and lease-list operations. Lease tokens are stored as SHA-256 hashes. This is a registry, placement and reservation prototype; it does not yet provision hosts or dispatch jobs to a provider.

## Initial deployment shape

Start with three warm workers, not eight paid machines:
- AMD x86-64 cache-focused worker.
- Intel x86-64 compatibility worker.
- ARM64 compatibility worker.

Use GitHub-hosted runners for burst capacity and CI. Increase the standby pool only after queue-time measurements show that the saved waiting time justifies the idle cost. First prove one warm worker can accept a job, isolate it, return results and recover cleanly after interruption.

## Research references (checked 2026-12-29)

- GitHub self-hosted runner autoscaling and ephemeral runner guidance: https://docs.github.com/en/actions/reference/runners/self-hosted-runners
- GitHub self-hosted runner capabilities: https://docs.github.com/en/actions/concepts/runners/self-hosted-runners
- AMD EPYC 9684X specifications: https://www.amd.com/en/products/processors/server/epyc/9004-series/amd-epyc-9684x.html
- AMD EPYC 9384X specifications: https://www.amd.com/en/products/processors/server/epyc/9004-series/amd-epyc-9384x.html
- Cherry Servers EPYC 9274F listing: https://www.cherryservers.com/pricing/dedicated-servers/amd-epyc-9274f
- OVHcloud Australia bare-metal catalogue: https://www.ovhcloud.com/en-au/bare-metal/prices/

Prices, stock and regional availability are snapshots. Recheck exact SKU, cache topology, tax, setup fees, bandwidth and cancellation terms before any purchase.
