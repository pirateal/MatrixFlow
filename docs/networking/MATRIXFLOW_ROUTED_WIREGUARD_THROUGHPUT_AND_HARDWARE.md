# MatrixFlow routed WireGuard throughput and hardware

**Date:** 2026-12-30  
**Branch:** `matrixflow-managed-wireguard-fabric-v1`  
**Primary integrated benchmark:** [GitHub Actions run 52719727211](https://github.com/pirateal/MatrixFlow/actions/runs/52719727211)  
**Repeat integrated benchmark:** [GitHub Actions run 52719727123](https://github.com/pirateal/MatrixFlow/actions/runs/52719727123)

## Executive result

MatrixFlow's managed WireGuard runtime successfully configured a Linux WireGuard router and routed traffic between two worker interfaces. With four parallel TCP streams, the integrated benchmark measured approximately **2.0 Gbit/s in each direction**.

| Run | Worker A → Worker B | Worker B → Worker A |
|---|---:|---:|
| 52719727123 | 2,069.548 Mbit/s | 2,143.250 Mbit/s |
| 52719727211 | 2,044.290 Mbit/s | 1,980.585 Mbit/s |

Across the two integrated runs, the observed range was **1,980.585–2,143.250 Mbit/s**. These are iperf3 four-stream TCP results routed through the WireGuard hub.

**Scope:** this is a same-host Linux network-namespace test using virtual Ethernet links. It proves that the MatrixFlow peer-reconciliation code can configure a functioning kernel-routed encrypted overlay in this test environment. It does not measure traffic between separate GitHub-hosted VMs, physical NICs, or separate CPU-cache domains.

## Hardware and software used in the benchmark

### Test host

- GitHub-hosted Actions runner image: `ubuntu-24.04`.
- Architecture: x86-64 / amd64.
- The workflow log identifies the runner image release as `ubuntu24/20261129.29`.
- The exact physical CPU SKU, allocated RAM and physical NIC model/speed were not captured in this run's benchmark output. They are therefore intentionally unspecified here.

### Three-node virtual topology

The benchmark creates three isolated Linux network namespaces on that one host:

1. `mf-wg-router` — central WireGuard router.
2. `mf-wg-a` — Worker A.
3. `mf-wg-b` — Worker B.

A Linux bridge and virtual Ethernet (veth) pairs provide the underlay between namespaces. Each namespace has its own network interfaces and routing context, but all three share the same physical host.

The encrypted overlay uses:

- Router: `10.240.0.1/24`
- Worker A: `10.240.0.2/24`
- Worker B: `10.240.0.3/24`
- WireGuard interface: `wg0`
- WireGuard MTU: `1420`
- Router UDP listen port in the isolated test: `51820`

Worker A and Worker B each establish a WireGuard peer relationship to the router. They do not have a direct WireGuard peer relationship with each other. Linux IPv4 forwarding on the router carries packets between the two worker overlay addresses.

### Tools and kernel components

- Linux WireGuard kernel data plane, configured with `wireguard-tools`.
- `iperf3` 3.16 for TCP throughput measurements.
- Linux network namespaces, bridge, veth, `iproute2`, and IPv4 forwarding.
- MatrixFlow Python runtime `experiments/network_node/wireguard_runtime.py` to reconcile the router's peer allow-list and overlay route from a MatrixFlow registry snapshot.

The workflow installs `wireguard-tools` and `iperf3` on the Ubuntu 24.04 runner before running `experiments/network_node/wireguard_loopback_bench.sh`.

## What MatrixFlow is building

The design separates the **control plane** from the **data plane**.

### MatrixFlow control plane

MatrixFlow is responsible for the identity and lifecycle decisions:

- Register workers and their WireGuard public keys.
- Allocate stable overlay IP addresses.
- Track active/inactive state and a generation number.
- Assign four workers as primary and four as warm standby in the intended eight-worker pool.
- Compile a validated peer configuration from the registry.
- Reconcile the live router peer set, remove stale peers, install allowed IPs and ensure the overlay route exists.
- Keep standby peers out of the active data plane unless explicitly promoted/included.

The durable registry/controller is implemented in `experiments/network_node/wireguard_controller.py`. The Linux peer reconciler is `experiments/network_node/wireguard_runtime.py`.

### Linux WireGuard data plane

WireGuard runs in the Linux kernel and carries authenticated, encrypted IP packets. MatrixFlow does not need to implement encryption or packet forwarding in Python for this path. Instead, MatrixFlow controls which peers are admitted and which overlay addresses are routed; the kernel handles packet encryption and forwarding.

This is intended to provide a fast interconnect for distributed MatrixFlow workers while retaining MatrixFlow ownership of registration, routing policy and worker roles.

## Why the eight-machine cache pool matters

Our high-cache acquisition experiments have separately acquired eight distinct GitHub-hosted Intel Xeon 6975P-C VMs, each reporting **480 MiB of guest-visible L3 cache**.

- 8 × 480 MiB = **3,840 MiB (3.75 GiB) aggregate L3** across eight separate machines.
- This is eight independent cache domains, not one shared 3.75 GiB cache.
- The intended topology is four active primary workers plus four warm standbys.

Those Xeon machines were **not** the hosts used for the local 2 Gbit/s WireGuard namespace benchmark. The next major qualification is to connect the actual separate high-cache VMs and measure their real network path.

## What is proven, and what is not

### Proven

- MatrixFlow registry and runtime tests passed on Ubuntu x86-64 and ARM64 in the integrated workflow.
- The eight-node registry policy can represent four primary and four standby workers.
- The same MatrixFlow runtime reconciler used in production design was invoked inside the benchmark router namespace.
- The three-node kernel WireGuard hub routed traffic in both directions.
- Two integrated runs measured roughly 2 Gbit/s per direction using four parallel TCP streams.

### Not yet proven

- 2 Gbit/s between separate GitHub-hosted VMs.
- 2 Gbit/s between the eight Xeon 6975P-C cache domains.
- Inbound UDP reachability to a GitHub-hosted runner acting as a hub.
- Eight-node WireGuard connectivity, router failover, or standby promotion under live traffic.
- Sustained throughput under a distributed MatrixFlow FP4 workload.

The separate eight-node direct UDP mesh experiments acquired eight Xeon workers but received zero authenticated UDP acknowledgements across the attempted peer relationships. A public egress IP is not proof of inbound reachability. Do not present the local benchmark as a solution to that connectivity problem.

## Next engineering sequence

1. Finish router lifecycle management: interface setup, key handling, listen port, MTU, firewall/reachability checks, heartbeat expiry and clean shutdown.
2. Implement authenticated endpoint registration and worker-side WireGuard configuration/reconnect, with generation fencing.
3. Test whether the selected hosted runners can reach a hub directly. Do not enable Cloudflare, Pinggy or another public ingress/relay without explicit approval.
4. Once the endpoint path is proven, acquire eight 480 MiB L3 Xeon 6975P-C workers and run a real hub-and-spoke test.
5. Measure payload sizes from 1 KiB through 4 MiB, both directions, concurrent streams, RTT percentiles, packet loss, CPU utilization and SHA-256 integrity.
6. Add a second router and test failover, route convergence and worker reconnection.
7. Only then run cache-resident MatrixFlow FP4 workloads across the distributed worker pool.

## Reproduction

On an Ubuntu 24.04 Linux host with WireGuard kernel support and the required privileges:

```bash
sudo apt-get update
sudo apt-get install -y wireguard-tools iperf3
sudo bash experiments/network_node/wireguard_loopback_bench.sh .
```

The benchmark creates and removes its temporary namespaces and bridge. The GitHub Actions workflow also runs the registry/runtime tests on x86-64 and ARM64.

## Related implementation and records

- [Managed WireGuard runtime milestone](MANAGED_WIREGUARD_RUNTIME_2026-12-30.md)
- `experiments/network_node/wireguard_controller.py`
- `experiments/network_node/wireguard_runtime.py`
- `experiments/network_node/wireguard_runtime_test.py`
- `experiments/network_node/wireguard_loopback_bench.sh`
- `.github/workflows/matrixflow-managed-wireguard-fabric.yml`
