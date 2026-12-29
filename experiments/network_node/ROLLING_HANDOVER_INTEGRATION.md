# Rolling handover over the authenticated MatrixFlow fabric

## Why this experiment exists

The resource-handover branch proved the coordinator state machine and
cross-architecture artifact transfer. The networking branch already contains
an authenticated TLS 1.3 reverse-link fabric with HMAC worker admission,
multiplexed streams, worker-ID routing, and exact IP:port allowlists.

This branch joins those two lines of work without changing the existing
network fabric implementation.

## First integration test

Run:

```bash
python -m py_compile experiments/network_node/tcp_mux_fabric.py
python experiments/network_node/tcp_mux_handover_transfer_test.py
```

The test starts a controller and two worker processes, authenticates both
reverse links, transfers a deterministic 16 MiB checkpoint through a
multiplexed stream, and verifies the returned byte count and SHA-256 receipt.

The test uses local subprocesses. It qualifies the encrypted/multiplexed data
path and bounded transfer, but is not a test of two independent hosted VMs,
cross-architecture execution, a live service route flip, or a 15-minute soak.

## Next integration gates

1. Run the same transfer between independent x86-64 and ARM64 hosted workers
   using the already-qualified internal overlay/rendezvous path.
2. Add a durable coordinator journal and per-service fencing epochs.
3. Replicate a checkpoint to a standby before promotion.
4. Add a logical-service route registry so the service identity points to the
   new worker only after checkpoint verification and fencing.
5. Test failed candidate, controller restart, lost old worker, duplicate
   worker identity, and stale writes.
6. Run repeated 15-minute worker rotations and record availability, bytes
   transferred, handover duration, recovery time, and state loss.

## Security boundary

Workers connect outbound. Each worker authenticates with the existing
run-scoped HMAC challenge over TLS 1.3. The Mux fabric routes only explicitly
allowlisted source/target/IP/port combinations. No shell, arbitrary host
lookup, or unrestricted IP forwarding is introduced.

Do not put reusable worker secrets in artifacts. For multi-job hosted runs,
use the existing authenticated rendezvous and short-lived run credentials.
