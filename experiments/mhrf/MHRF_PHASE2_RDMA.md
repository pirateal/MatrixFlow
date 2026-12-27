# MHRF Phase 2 — direct two-worker RDMA qualification

## Objective

Prove or disprove that two separate GitHub-hosted worker VMs can perform a real
hardware-verbs transfer through the RDMA devices found in MHRF Phase 1.

Phase 1 exposed two principal hardware families:

- x86-64 ConnectX virtual functions using the `mlx5` verbs provider.
- ARM64 Microsoft Azure Network Adapter devices using the `mana` verbs provider.

The prior Phase 1 profiles had the RDMA kernel links visible, but `ibv_devinfo`
was not installed. That means those profiles did not establish userspace verbs
access or a peer transfer.

## What this phase does

The workflow now runs four independent server/client pairs per runner pool:

| Pair slots | Server runner | Client runner | Candidate providers |
|---|---|---|---|
| x86-64 0–3 | ubuntu-24.04 | ubuntu-24.04 | mlx5 and MANA where exposed |
| ARM64 0–3 | ubuntu-24.04-arm | ubuntu-24.04-arm | MANA and mlx5 where exposed |

Allocations are ephemeral and may expose different RNIC families even under
the same runner label. Each pair is independently qualified and reported.

Each worker installs the Ubuntu RDMA userspace stack and collects:

- kernel-visible RDMA device and port state;
- `ibv_devices` and `ibv_devinfo` provider access;
- installed `libmana` / `libmlx5` provider libraries and `librdmacm`;
- RoCE GID table entries, GID type and associated netdev;
- perftest support and version;
- RDMA kernel driver and PCI identification.

A server starts `ib_write_bw` in RDMA-CM mode and registers its private
endpoint in the shared broker pool. A client with its own RoCE v2 GID and
private netdev address claims one unassigned ready server, then runs an RDMA
WRITE benchmark with `ib_write_bw -R`. The broker prevents two
clients from claiming the same single-use perftest server. When the installed
perftest supports it, data validation is also enabled.

The rendezvous service uses an authenticated, temporary HTTP tunnel for
metadata only. It does **not** forward the RDMA data path and its throughput is
never included in the RDMA measurement.

## Pass criteria

A pair is only marked `RDMA_WRITE_PASS` when:

1. the selected kernel device is visible;
2. `ibv_devices` lists it and `ibv_devinfo` can open it;
3. the expected userspace provider is installed;
4. an active port and usable RoCE GID are available;
5. the second independent worker can reach the server through its private address;
6. the `ib_write_bw` client exits successfully and reports a measured bandwidth result.

An active `rdma link` without steps 2–6 is not a peer RDMA pass.

## Result meanings

| Result | Meaning |
|---|---|
| `LOCAL_RDMA_READY` | Local verbs provider, active port, GID and perftest appear usable. |
| `KERNEL_DEVICE_USERSPACE_UNAVAILABLE` | Kernel exposes an RDMA device but userspace verbs cannot open it. |
| `VERBS_DEVICE_NO_ACTIVE_ROCE_GID` | Verbs opens the device, but there is no usable active GID. |
| `PRIVATE_PATH_UNREACHABLE` | The second VM could not complete the direct private endpoint path. This is not proof of a broken HCA. |
| `RDMA_CM_FAILED` / `PERFTEST_FAILED` | A direct RDMA-CM/perftest attempt failed; inspect the worker log. |
| `RDMA_WRITE_PASS` | An actual RDMA WRITE benchmark completed between two separate workers. |

## Local diagnostic

On an Ubuntu 24.04 worker:

~~~bash
sudo apt-get update
sudo apt-get install -y rdma-core ibverbs-providers ibverbs-utils perftest iproute2 pciutils ethtool

ibv_devices
ibv_devinfo -v
rdma link
ib_write_bw --help

python3 experiments/mhrf/rdma_probe.py self-test
python3 experiments/mhrf/rdma_probe.py collect --output rdma-profile.json
~~~

The script intentionally does not modify IP addressing, routes, MTU, PFC,
congestion control or kernel modules. It only inspects the current allocation.

## Important network limits

The standard GitHub-hosted workers are isolated, ephemeral VMs. A private
address and active RDMA port do not guarantee the workers share a routable
RoCE fabric. The direct peer test is deliberately attempted rather than
assuming that the VMs share a subnet.

If the direct path fails, the report distinguishes:
- local HCA/provider failure;
- missing GID/netdev configuration;
- missing route or blocked private peer path;
- RDMA-CM/perftest negotiation failure.

A Cloudflare tunnel cannot substitute for RoCE. It is used only for short-lived
control-plane rendezvous. RDMA packets must travel directly through the
underlying network path between the two RNICs.

A positive GitHub-hosted result is a transient proof for that pair of runner
allocations. It is not a guarantee that later allocations will share the same
network path or that those VMs can be kept alive.

## Security and data handling

The rendezvous bearer token is generated per workflow run, masked from logs,
and shared only through a one-day workflow artifact so the two worker jobs can
register. It authorizes only the small metadata API in the temporary broker;
it is not a GitHub token and grants no repository or cloud permissions.

The worker artifacts redact private IPv4 addresses and omit raw GID values,
MAC addresses and QP secrets. The broker's final status/report endpoints
expose only worker IDs, device names, state and transfer results. Private
endpoints are kept in the in-memory broker only for the duration of the run.

## Next step after this test

If either provider has local readiness but GitHub workers cannot reach one
another, move the same pair harness to two controlled Azure/AWS VMs attached to
a common RDMA-capable private network. That is the environment where MANA or
ConnectX hardware can be configured with the required private addressing,
routing and, where necessary, fabric QoS. Retain TCP/QUIC as the transport
fallback for workers outside that fabric.


## Dynamic cross-architecture pairing

The current qualification batch uses a shared `roce_fabric` candidate pool. Any ready server can be claimed by one ready client regardless of CPU architecture. The server's selected GID must be RoCE v2 and mapped to a netdev with private IPv4. The broker reserves each server for at most one client and collects an individual result per client.


## GID selection correction

The first dynamic cross-architecture attempts reached the server rendezvous but failed during RDMA-CM address resolution (`ADDR_ERROR`). The local probe exposed two RoCE v2 GID entries on the same MANA interface, while the previous selection policy chose the lowest index without distinguishing IPv6 link-local from IPv4-mapped GIDs. The probe now records only the GID address family (never the raw GID), and prefers an IPv4-mapped RoCE v2 entry when present. Qualification reports include the selected GID index and family. This is a hypothesis-driven correction; only the next successful direct RDMA WRITE can validate it.
