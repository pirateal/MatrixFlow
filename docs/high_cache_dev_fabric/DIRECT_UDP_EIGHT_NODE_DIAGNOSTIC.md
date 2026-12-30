# Eight-node direct UDP mesh diagnostic

**Date:** 2026-12-30  
**Branch:** `matrixflow-high-cache-dev-fabric-v1`  
**Workflow run:** [52712105530](https://github.com/pirateal/MatrixFlow/actions/runs/52712105530)

## Acquisition result

Eight distinct GitHub-hosted Ubuntu 24.04 runner VMs were simultaneously qualified as Intel Xeon 6975P-C with exactly 480 MiB of guest-visible L3 cache each.

- Eight distinct runner IDs were recorded.
- Eight cache domains represent 3,840 MiB (3.75 GiB) aggregate guest-visible L3 capacity. This is not one shared cache.
- The eight selected runner job intervals overlapped for 146 seconds.
- Four workers were labelled primary and four warm standby by the coordinator's selection logic.
- The coordinator in this run still used its old push-event fallback of four, so its successful assertion verified only the four-primary subset. The workflow default is corrected to eight in the subsequent commit; rerun to verify the full 4+4 assertion.

## Direct mesh result: failed

The new `direct_udp_mesh.py` experiment was executed by all eight selected VMs.

Control plane:
- All eight workers published run-scoped ephemeral X25519 public keys.
- Every worker derived pairwise keys and published its peer endpoint records encrypted with AES-GCM.
- All eight workers selected the same scheduled punch timestamp.
- GitHub issue comments carried rendezvous metadata only; they did not carry UDP payload data.

Data plane:
- Each worker attempted 75 authenticated UDP probes to each of its seven peers.
- Total attempted directed peer relationships: 56.
- All eight worker reports recorded zero received probes and zero authenticated acknowledgements from every peer.
- Invalid/tampered packet count was zero; the peers did not receive packets to validate.
- Therefore, the eight-node direct UDP mesh is **not qualified**. No IP overlay, routed application traffic, or distributed FP4 workload was established by this experiment.

This differs from the earlier x86-to-ARM direct UDP pair qualification. The pair result does not generalize to eight same-architecture Ubuntu 24.04 runners. A single STUN server-reflexive endpoint per runner is insufficient for this cohort's observed network path. Possible causes include endpoint-dependent NAT mapping/filtering or same-egress hairpin restrictions; this run does not distinguish them.

## Next network gate

1. Use the redacted endpoint-topology counters added after this run to compare mapped public IPv4 address sharing without logging addresses.
2. Qualify peer-specific NAT candidates / ICE-style connectivity checks for the x86 cohort, or stop treating direct UDP as the default for this runner network.
3. If direct peer connectivity remains unavailable, request approval before enabling a public TCP ingress relay. The existing MatrixFlow pinned TLS 1.3 + authenticated MuxTunnel overlay is the known four-worker fallback, but its current hosted workflow uses public ingress and must not be silently enabled.
4. Only after transport is established, extend the fixed four-node TUN registry to eight nodes, validate all 56 directed routes with SHA-256, then test controller failover and standby promotion.

## Interpretation

The run proves that eight matching cache-capable VMs can be acquired and held simultaneously for a useful interval. It does not prove that those VMs form a networked primary/standby fabric. Keep acquisition, transport, routing, and failover as separate qualification gates.
