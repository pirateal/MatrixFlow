# Two-runner MatrixFlow communication test

Date: 2026-12-28  
Workflow run: [52267330040](https://github.com/pirateal/MatrixFlow/actions/runs/52267330040)  
Branch: `cache-aware-matrixflow-lab`

## Result

**The actual data-plane tests passed on two independent GitHub-hosted Linux runners.** Machine A's job completed successfully. Machine B's job reached and verified all server-side UDP/TCP checks, but the overall workflow was marked failed because its final issue-comment notification command returned a GitHub CLI argument-parsing error (`accepts 1 arg(s), received 2`). The data tests themselves passed.

A follow-up workflow revision removes that unnecessary completion-comment dependency and lets Machine B conclude from the server process exit and its integrity markers.

## Actual machines used

| Role | Architecture | CPU | Logical CPUs | RAM | Shared L3 |
|---|---|---|---:|---:|---:|
| Machine A | x86-64 | AMD EPYC 7763 64-Core | 4 | 15.6 GiB | 32 MiB |
| Machine B | ARM64 | Neoverse-N2 | 4 | 15.6 GiB | 128 MiB |

This run proves cross-architecture communication, but it did **not** obtain the 480 MiB L3 host from the earlier six-runner survey. GitHub-hosted runner labels allocate ephemeral VMs and do not pin a specific CPU model/cache. Hardware must be measured on every run.

## Verified communication

### Authenticated MatrixFlow overlay

- Both workers authenticated to the OIDC-protected controller.
- Both established sender and receiver channels.
- Machine A hosted the controller and tunnel; Machine B joined as the remote worker.
- TUN interfaces used `10.240.0.1` and `10.240.0.2`.

### SSH and SCP

- Machine B ran OpenSSH bound only to `10.240.0.2:2222`.
- Machine A verified Machine B's Ed25519 host-key fingerprint over the overlay.
- Public-key authentication succeeded.
- SCP A→B: 65,536 bytes, SHA-256 `ad2a30b57176472b1d550518b6adaecff2264a37e58b93712b461c175bebad5a`.
- SCP B→A: 65,536 bytes, SHA-256 `9aac58f56f46d300455ee5dd277f790b548ea667e0e406e39a283014fcf9bb7e`.
- Both directions were verified by comparing remote and local SHA-256 values.

### UDP

- 16 datagrams of 1,024 bytes in each direction.
- All sequence numbers and payloads matched.
- Median RTT: 342.16 ms.
- 95th-percentile RTT: 410.93 ms.
- Minimum/maximum RTT: 311.72 / 469.22 ms.

### TCP

- Four simultaneous TCP streams.
- Each stream transferred 65,536 bytes in each direction.
- Total verified payload: 262,144 bytes A→B and 262,144 bytes B→A.
- All four stream payloads passed SHA-256 verification.
- Aggregate bidirectional rate: 0.1114 MiB/s over 4.489 seconds.

Machine B independently logged:
- `MFCOMM_UDP_SERVER_PASS packets=16 bytes=16384`
- `MFCOMM_TCP_SERVER_PASS streams=4 request_bytes=262144 response_bytes=262144`
- `MFCOMM_SERVER_PASS`

## Interpretation

The current MVTCP/Cloudflare relay path is functional for ordinary Linux TCP and UDP traffic, including SSH/SCP. The measured 342 ms median UDP RTT and 0.1114 MiB/s short TCP probe rate are the baseline for this specific GitHub-hosted relay path; they are not the runner's raw network capacity.

The next optimization target is reducing relay round-trip and polling overhead, then comparing this transport with direct peer connectivity where available. Model inference should be tested only after this baseline is stable.

## SSH service repair

The first SCP attempt failed because the authorized-keys file was root-owned and unreadable after sshd dropped privileges. The workflow now installs the key file owned by the runner account and places sshd's PID file under `/run/sshd`. The subsequent run accepted the key and completed both SCP directions.
