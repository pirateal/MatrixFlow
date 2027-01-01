# Hardware Pool State Store



## GitHub-backed configuration and recovery state

The feature branch `matrixflow-github-state-network-v1` adds a two-branch GitHub state store and authenticated `pool-control` RPC operations. The controller is the only GitHub writer; workers can publish and restore reviewed non-secret configuration over the existing MuxTunnel network. See `docs/hardware/MATRIXFLOW_GITHUB_STATE_NETWORK.md` for the storage layout, security limits and commands. The first hosted qualification also performs a real worker-to-controller-to-GitHub write/read/replica-verification round trip.


The current hosted qualification is rerun after the exact-key-path fix and the generation-1-only state smoke test. It also exercises controller takeover and the existing eight-worker failover workflow.


Workflow command cleanup: the duplicate timeout invocation has been removed; the next hosted run will validate both controller generations and all eight worker exits.


The last complete qualification passed: run 53111280593 (13/13 jobs). It verified the remote worker state write/read and identical primary/mirror Git blob SHA-1s. The follow-up qualification also passed: run 53111550920 published a run-scoped configuration from x86-64 worker 1 and restored it on ARM64 worker 5, with a byte-for-byte comparison and identical primary/mirror blob IDs.
