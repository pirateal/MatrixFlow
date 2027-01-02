# MatrixFlow KVM Orchestration Platform — Phase 1

**Branch:** `matrixflow-kvm-orchestrator-v1`  
**Base:** `matrixflow-kvm-os-cluster-lab-v1`  
**Main:** untouched; no merge performed.

## Implemented control plane
1. Host registration with architecture, KVM availability, vCPU, RAM and storage.
2. Heartbeat freshness; stale hosts are excluded from placement.
3. x86-64 and ARM64 architecture-aware placement.
4. KVM capability checks and strict no-overcommit resource accounting.
5. SQLite WAL/FULL durable reservations and atomic multi-VM plans.
6. Dry-run default, explicit commit, idempotent replay and release.
7. Authenticated bounded HTTP API, loopback bind by default.

Scheduler uses largest-request-first ordering and deterministic best-fit placement. A committed plan reserves resources; it does not mean a VM has booted.

## Existing MatrixFlow building blocks
This is additive. Existing KVM experiments and `VmWorkerExecutor` cover parts of QEMU lifecycle, guest boot evidence, stop/reconcile, checkpoint and restore. Next connect scheduler host records to authenticated worker agents and map committed VM specs to the allowlisted VM executor. Native VMM remains experimental and is not the default backend.

## Security boundary
- Loopback bind and bearer token required for every API route.
- No arbitrary shell, host paths, image paths or QEMU flags.
- No Cloudflare exposure or Tailscale dependency.
- No GPU/CUDA dependency.
- Bearer HTTP is local-prototype security only; remote agents require TLS with pinned identity or mTLS, replay protection and scoped authorization.
- Reservations are scheduler state, not hypervisor-enforced quotas.

## Qualification gates
- [x] Scheduler, capacity, idempotency and API tests implemented.
- [ ] GitHub Actions test result.
- [ ] Real KVM worker registration and VM create/stop integration.
- [ ] Cross-host encrypted controller-to-agent transport.
- [ ] Node loss, stale-host quarantine, reservation recovery and controller restart tests.
- [ ] Dashboard and external ingress after internal security gates.

## Next phase
Build worker-agent adapter against `VmWorkerExecutor`, beginning with authenticated inventory/heartbeat and allowlisted create/stop/status. Then test two independent KVM hosts, followed by the four-guest topology. Ubuntu x86-64 and ARM64 remain compatibility targets. No merge to `main` without explicit approval.
