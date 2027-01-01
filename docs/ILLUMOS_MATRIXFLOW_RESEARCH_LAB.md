# MatrixFlow illumos / Solaris Research Lab

Status: initial implementation and boot-smoke qualification
Branch: embodied-live-url-auth
Scope: experimental only; no changes to main.

## Objective

Qualify an illumos-family guest as a MatrixFlow experimental node, then test reusable operating-system capabilities relevant to distributed compute:

1. OpenZFS: checksums, datasets, snapshots, clones and send/receive.
2. DTrace: safe probe discovery first, then bounded tracing of MatrixFlow processes and system calls.
3. Zones: isolation, resource controls and zone lifecycle.
4. SMF: service definitions, dependency ordering, health and restart behaviour.
5. Networking: IPADM, datalinks, VNIC/Crossbow where supported, IPMP and authenticated MatrixFlow transport.
6. RBAC and resource controls: least-privilege worker identities and CPU/memory limits.
7. MDB: kernel/process diagnostics.

## Platform choice

Start with OpenIndiana Hipster x86-64, using the minimal installation ISO. The project publishes Live, Text and Minimal images; the 2026.10 snapshot is the initial reproducible candidate.

- Downloads: https://www.openindiana.org/downloads/
- Handbook: https://docs.openindiana.org/handbook/getting-started/
- illumos features: https://illumos.github.io/docs/about/features/
- OpenIndiana 2026.10 announcement: https://www.openindiana.org/announcements/openindiana-hipster-2026-10-announcement/

## GitHub runner execution model

GitHub-hosted Ubuntu runners remain the physical host. QEMU TCG is used for the first guest boot experiment; this does not require nested KVM and is not a native Solaris runner. The workflow downloads the published ISO and its adjacent SHA-256 checksum, verifies it, boots a bounded headless VM attempt, and preserves serial output plus QEMU diagnostics as artifacts.

A boot result is only considered confirmed if the guest emits recognizable OpenIndiana/illumos console evidence. An empty or unsupported serial console is recorded as inconclusive rather than treated as a successful boot. QEMU TCG results are functional qualification only, never hardware-performance measurements.

The first CI milestone is intentionally a bootability probe, not an unattended installation. OpenIndiana's documented text installer is interactive. A later milestone can use a supported cloud image or a controlled installation method after the boot path and console are established.

## MatrixFlow integration principles

- Reuse the existing MatrixFlow authenticated networking and routing implementation; do not create a parallel network.
- Keep the illumos guest an experimental worker until reconnect, identity, authorization and task execution pass.
- Keep the guest agent portable C11/POSIX where practical; isolate OS-specific probes behind capability detection.
- No Tailscale dependency.
- No secrets or long-lived credentials in artifacts.
- Do not report emulated CPU/cache performance as physical hardware results.

## Staged test plan

### Stage 0 — boot and platform discovery
- Verify ISO checksum.
- Boot OpenIndiana under QEMU TCG on Ubuntu x86-64.
- Capture boot console and emulator diagnostics.
- Establish guest identity, architecture, release and available services.

### Stage 1 — OS capability probe
- Record uname, isainfo, psrinfo, prtconf, svcs, zpool, dtrace, zonecfg, ipadm, dladm, ipmpstat, RBAC and MDB availability.
- Discover DTrace probes without enabling invasive tracing.
- Inspect SMF service state.
- Create and destroy a disposable ZFS file-backed pool only when explicitly enabled and supported.
- Record zone and resource-control capabilities without altering the host.

### Stage 2 — portable MatrixFlow worker
- Build a minimal C11/POSIX capability and transport probe on illumos.
- Connect through the existing MatrixFlow authenticated bidirectional fabric.
- Validate identity, bounded messages, SHA-256 payload integrity, heartbeat and reconnect.
- Keep Linux controller and Ubuntu x86/ARM workers unchanged.

### Stage 3 — technology experiments
- ZFS snapshot/clone/send/receive recovery tests.
- DTrace bounded syscall/network/process profiling.
- SMF-supervised worker lifecycle and dependency recovery.
- Zones and resource-control isolation.
- VNIC/IPMP networking and failover where the guest driver model supports them.
- RBAC least-privilege worker execution.

### Stage 4 — comparative results
Compare correctness and operational behaviour across Ubuntu x86-64, Ubuntu ARM64 and illumos. Separate functional results from timing results; do not compare emulated guest timings with bare-metal CPU/cache measurements.

## Acceptance criteria

A feature is marked PASS only when a reproducible test, captured output and environment details exist. Unsupported guest hardware features are marked NOT SUPPORTED; absent console evidence is INCONCLUSIVE; untested capabilities remain NOT RUN. No claims of Solaris technology support are inferred solely from command presence.

## Current status

- [x] Branch and existing MatrixFlow infrastructure inspected.
- [x] OpenIndiana selected as first illumos-family target.
- [ ] QEMU boot-smoke workflow executed.
- [ ] Guest capability probe executed inside OpenIndiana.
- [ ] Authenticated MatrixFlow guest worker connected.
- [ ] ZFS, DTrace, SMF, Zones, networking and RBAC experiments completed.
