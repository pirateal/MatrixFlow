# MF-vNUMA v0.3 — live page caching and single-writer invalidation

Eight independent GitHub-hosted x86-64 runner VMs communicate through the authenticated
MFC1 outbound HTTPS relay. Each worker owns two 4 KiB pages and fetches both pages from
each of the other seven workers. All remote page bytes and version-0 tags are checked.

## Single-writer coherence test

Worker 0 is the designated writer for its page 0. After all seven peers report that
their initial remote pages are cached, Worker 0 broadcasts GO and invalidates page 0
on every peer. Each peer evicts its cached copy and returns an application-level ACK.
Only after all seven ACKs does Worker 0 advance the page to version 1 and push the
updated 4 KiB page to all readers. Each reader checks the version and complete bytes,
then acknowledges the update.

Acceptance target: 8 authenticated workers, 112 initial remote page reads, 7 cache
invalidations, 7 invalidation ACKs, 7 verified version-1 page updates, and 266 total
acknowledged MFC1 messages.

The relay routes addressed messages through a gateway; this is not direct peer-to-peer
IP. This is explicit message-based coherence with one designated writer, not hardware
cache coherence, a Linux NUMA node, or transparent x86 load/store access. The runners
are ephemeral VMs; their RAM is not physically pooled. It does not yet support
concurrent writers, atomics, memory ordering, crash recovery, or arbitrary programs.

## Linux worker operating systems

The live workflow pins every job to `ubuntu-24.04`. Worker 0 runs in the gateway
job; workers 1–7 run in seven separate matrix jobs. Each job is a separate
GitHub-hosted Linux runner VM with its own Linux kernel and isolated process,
filesystem, and memory environment. A Linux preflight probe records distribution,
kernel release, x86-64 architecture, CPU model/count, visible RAM, cgroup memory
limit (when exposed), and root filesystem capacity. The probe fails if the worker
is not Linux or not x86-64.

These are ephemeral Linux VMs, not eight guest operating systems installed by
MatrixFlow onto permanent hardware. They do not share a physical kernel, RAM,
filesystem, or CPU cache. MFC1 remains the explicit inter-worker message network.

## NATS leaf-node experiment

The separate `mf-nats-leaf-mesh.yml` workflow downloads the current official
NATS Server release and starts eight independent NATS server processes on one
Ubuntu runner. Worker 0 is the hub; workers 1–7 are leaf servers that initiate
outbound WebSocket leaf connections to the hub. Each worker then connects to its
local NATS server as an ordinary client. The test sends one addressed message
between every ordered pair of distinct workers (56 messages total) and checks
delivery and payload identity.

This is a local protocol/integration validation: it proves the NATS server,
WebSocket leaf transport, and bidirectional subject routing work together. It
does **not** yet prove cross-VM routing through Cloudflare, nor does it pool RAM
or provide hardware cache coherence. A later live test will connect separate
GitHub runner VMs through an authenticated public ingress. The NATS test is
isolated from the working MFC1 workflow.

NATS reference: https://docs.nats.io/learn/topologies/leaf-nodes
WebSocket leaf reference: https://beta-docs.nats.io/learn/websocket/leaf-nodes-over-websocket


## NATS cross-VM leaf mesh experiment

Workflow: `.github/workflows/mf-nats-cross-vm.yml`. Script: `experiments/mf_vnuma/nats_cross_vm_mesh.py`.

This experiment moves beyond the successful same-runner eight-process proof. Worker 0 runs an authenticated NATS hub with a WebSocket listener behind a temporary HTTPS tunnel. Workers 1–7 each run their own NATS server process on a separate Ubuntu 24.04 GitHub runner and initiate outbound WSS leaf connections. The hub credential is restricted to `LEAFNODE_WS` and is distributed to same-run workflow jobs as a short-lived, access-controlled Actions artifact. The public issue rendezvous contains only the temporary tunnel URL, never the credential.

Acceptance requires all seven leaf nodes to become ready and all eight workers to receive seven unique, correctly addressed payloads (56 directed messages total). This is a messaging test, not shared RAM, hardware cache coherence, or a transparent distributed x86 machine. GitHub runners remain ephemeral hosted VMs.


## Native TCP/IP full-mesh experiment (Tailscale overlay)

The workflow `.github/workflows/mf-tailscale-tcp-mesh.yml` is the next networking milestone. Unlike MFC1 application messages, this test creates a private routed overlay network and opens ordinary Linux TCP sockets between the eight independent GitHub-hosted Ubuntu runners.

### One-time Tailscale setup

This experiment uses Tailscale's recommended GitHub Actions workload identity federation. In the Tailscale admin console:

1. Create the tag `tag:matrixflow-ci`.
2. Create a federated OIDC identity for GitHub Actions with the `auth_keys` scope.
3. Configure the tailnet access policy to allow `tag:matrixflow-ci` nodes to communicate with one another on the test port (or all ports during this isolated test).
4. In the GitHub repository settings, add encrypted Actions secrets:
   - `TS_OAUTH_CLIENT_ID`
   - `TS_AUDIENCE`

The workflow uses ephemeral Tailscale nodes and removes them after each run. Do not put a reusable personal device key in source code. See the [Tailscale GitHub Action documentation](https://tailscale.com/docs/integrations/github/github-action).

### Acceptance test

Each of eight independent Ubuntu 24.04 runners joins the same tailnet with a unique hostname. They publish their private overlay IPv4 address as a run-scoped artifact, discover all eight addresses, then each worker:

- binds a TCP server to its own Tailscale IPv4 address on port 43123;
- opens seven outbound TCP connections, one to each peer;
- sends a 64 KiB binary payload with source, destination, run ID and SHA-256;
- validates the peer's acknowledgement;
- accepts and validates seven inbound TCP connections from the other workers.

Cluster-wide acceptance is 56 directed worker-to-worker TCP connections, 56 verified 64 KiB payloads and 56 acknowledgements, with all eight workers passing. Each connection is ordinary IPv4/TCP carried over the encrypted Tailscale overlay; the overlay may use direct peer paths or DERP relay paths depending on NAT conditions.

This is a genuine TCP/IP overlay test, unlike the existing MFC1 HTTP message relay. It does not create a shared physical LAN or shared memory, and it does not prove that all packets take direct paths between public network interfaces. The runner VMs remain ephemeral GitHub-hosted machines.

