# MatrixFlow Hardware Pool Worker Runtime

**Status:** first runtime pilot implemented; cross-architecture CI qualification pending.
**Branch:** matrixflow-hardware-pool-runtime-v1

## Objective

Provide one reusable, lightweight worker runtime that discovers the local
machine, registers into a pool, advertises capabilities and executes only
bounded approved work. Initial targets are Ubuntu x86-64 and ARM64.

## Implementation

Source: experiments/hardware_pool/

- worker.py: read-only host inventory, worker identity/status, strict task
  validation and two bounded built-in capabilities.
- pool.py: in-process worker registry and capability-aware dispatcher.
- test_runtime.py: inventory, lifecycle, task safety, FP4 correctness,
  architecture selection, duplicate identity and cache constraint tests.
- workflow matrixflow-hardware-pool-runtime.yml: x86-64 and ARM64 qualification
  plus a two-worker dispatch smoke test.

## Security and network boundaries

The worker has no arbitrary shell/Python executor. It does not install packages,
change host configuration, open inbound ports or expose an unauthenticated
network service. Inventory is read-only and describes guest-visible data.
Initial tasks are system.inspect and fp4.vector_add, capped at 65,536 cells.

Do not replace the established MatrixFlow network fabric. The next step is to
adapt worker registration, heartbeat, task lease, result and audit messages
onto the existing authenticated outbound reverse-link and multiplexed
transport in experiments/network_node/. Keep task execution transport-independent.
Do not create a parallel VPN or require Tailscale.

## Acceptance criteria

1. Same unit suite passes on Ubuntu x86-64 and ARM64.
2. Inventory JSON is emitted on both architectures.
3. Two workers register and accept a capability-routed FP4 task.
4. Output and SHA-256 digest match an independent expected result.
5. Unknown capabilities, invalid FP4 values, duplicate identities and unmet
   cache requirements fail closed.

A passing workflow qualifies the local worker runtime across two architectures.
It does not yet qualify remote pool connectivity, persistent daemons, durable
queues or controller failover.
