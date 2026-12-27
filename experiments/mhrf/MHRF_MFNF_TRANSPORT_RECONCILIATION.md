# MHRF / MFNF transport reconciliation — 2026-12-28

## Executive result

The project now has three distinct evidence classes. They are complementary, not interchangeable:

1. **MFNF coordinator relay primitives** validate framing, authenticated worker sessions, TLS on a loopback coordinator, and a small two-worker INT4 task. The successful MFNF workflow is a local single-runner TCP relay test plus separate artifact-based worker jobs. It does not prove a cross-runner direct path.
2. **MHRF Phase 3 HTTPS relay** has successful x86-64 ↔ ARM64 payload exchange through a temporary HTTPS relay. Phase 3D verified 64 MiB each direction at concurrency 1/2/4/8; reported aggregate application-level goodput rose from 2.040 to 6.669 MiB/s. This is a WAN-capable application relay result, not raw TCP or RDMA.
3. **MHRF Phase 4 direct private TCP** selected an ARM64 peer through the metadata rendezvous, but the x86-64 client timed out connecting to the advertised private IPv4 address. The JSON artifact says `TCP_DIRECT_FAILED`. The enclosing workflow was incorrectly green because the CLI returned integer 2 from `main()` without raising a process exit status.\n4. **MHRF Phase 2 RDMA qualification** discovered some MANA/RoCE v2 candidates, but the report contains zero `RDMA_WRITE_PASS` results and no bandwidth values. Most candidates lacked a usable verbs provider/GID; the two usable cross-worker cases hit no-route or timeout errors. Therefore this run did not qualify actual RDMA data movement.

## Evidence ledger

| Track | Workflow | Evidence | Correct interpretation |
|---|---|---|---|
| MFNF two-worker tile + local TLS relay | [52067085499](https://github.com/pirateal/MatrixFlow/actions/runs/52067085499) | Five jobs passed; INT4 reference result validated; coordinator relay ran on loopback | Protocol and local relay correctness only; artifact handoff between jobs is not live peer TCP |
| MHRF Phase 3D concurrent binary relay | [52081517076](https://github.com/pirateal/MatrixFlow/actions/runs/52081517076) | x86-64 and ARM64 relay workers passed integrity checks at 1/2/4/8 concurrency | HTTPS relay application goodput; not direct TCP/RDMA |
| MHRF Phase 4 direct TCP | [52083668282](https://github.com/pirateal/MatrixFlow/actions/runs/52083668282) | Broker peer discovery succeeded; client selected ARM64 peer; direct socket timed out; artifact status is `TCP_DIRECT_FAILED` | No successful direct worker-to-worker TCP qualification |\n| MHRF Phase 2 RDMA | [52075759091](https://github.com/pirateal/MatrixFlow/actions/runs/52075759091) | 14 candidate outcomes collected; no `RDMA_WRITE_PASS`; no bandwidth result | Provider/path discovery only; no qualified RDMA transfer |

### Phase 3D measured result

The documented aggregate application-level rates were 2.040, 3.583, 5.202 and 6.669 MiB/s at concurrency 1, 2, 4 and 8 respectively. Both workers reported matching transfer verification. This supports bounded parallelism on the relay path; it does not establish saturation or a direct-network rate.

### Phase 4 failure detail

The client log at job 161048615994 reports:

- `MHRF_TCP_PEER_SELECTED architecture=aarch64`
- `MHRF_TCP_FAIL timed out`

The downloaded artifact `mhrf-phase4-tcp-client-result.zip` contains `TCP_DIRECT_FAILED` with error `timed out`. The job nevertheless completed successfully because the script's `main()` returned 2 but the module entry point discarded that value. This milestone corrects that false-green condition.

## Unified architecture boundary

Keep one logical task/tile contract and multiple transport adapters:

- **MFNF envelope / MF4 framing:** canonical tile identity, tensor metadata, sequence and integrity fields.
- **Direct TCP adapter:** best-effort low-latency peer path when route and firewall policy permit; independently qualified, never inferred from rendezvous success.
- **Authenticated HTTPS relay adapter:** fallback for arbitrary outbound-only workers; bounded queue, chunking, acknowledgements and end-to-end hashes.
- **RDMA adapter:** separate future capability, only enabled after provider, device, link, peer reachability and actual RDMA data movement are verified.

The metadata broker/rendezvous is control plane only. It must not be counted as payload transport. The relay is an explicit fallback, not an invisible substitute for failed direct TCP. Preserve transport labels and measurements in every report.

## Safety and isolation

This reconciliation and regression workflow perform local unit tests only. They do not start a public listener, tunnel, reverse proxy, rendezvous endpoint, desktop session, VNC/noVNC process, or Cloudflare service. No secrets or endpoint data are committed. The existing Phase 4 workflow has previously used a temporary HTTPS control tunnel and a worker bound to 0.0.0.0; do not rerun that deployment-style workflow without explicit approval.

## Next qualification sequence

1. Run the local regression suite and ensure a direct TCP failure exits nonzero.
2. Fix the underlying Phase 4 reachability question only in a separately approved, tightly bounded experiment; first establish whether runner ingress is blocked or private address spaces are isolated.
3. If private TCP is unavailable, use the proven HTTPS relay adapter and record the fallback explicitly.
4. Add a common MFNF tile-envelope adapter test over both local TCP and the relay framing, preserving SHA-256 and sequence validation.
5. Only after transport correctness is stable, benchmark latency and goodput with repeated runs and matched payloads.
