# MatrixFlow Eight-Worker Pool: Separate-Runner Controller Takeover

**Status:** Qualification passed; production durability remains incomplete.  
**Qualification date:** 2026-12-31  
**GitHub Actions run:** [52911253576](https://github.com/pirateal/MatrixFlow/actions/runs/52911253576)  
**Verified source branch:** `matrixflow-hardware-pool-remote-v2`  
**Verified source commit:** `34e2f8012808fb5521cf64e144d45a64178d6648`

> This document preserves the verified result in the main-branch documentation history. The executable implementation and its full dependency set remain on the source branch; this record does not claim that those files have been integrated into `main`.

## Result

The workflow completed successfully with all 13 jobs passing:
- Local preflight.
- Separate controller generation 1 and generation 2 jobs.
- Ubuntu x86-64 and ARM64 cross-architecture tests.
- Eight independent worker jobs: four x86-64 and four ARM64.

Generation 1 and generation 2 ran on different GitHub-hosted controller runners. Generation 2 restored the SQLite state artifact produced by generation 1, published a higher rendezvous generation, and accepted worker reconnections.

## What was verified

### Generation 1
- Eight workers registered and authenticated.
- The controller deliberately disconnected `pool-worker-4` after it claimed a task.
- The controller recovered abandoned task `pool-fp4-1` on promoted standby `pool-worker-2`, attempt 2.
- All four initial FP4 tasks completed and their SHA-256 digests were verified.
- The controller closed sessions, checkpointed SQLite WAL, and uploaded the database as workflow artifact `matrixflow-controller-state-g1` (artifact ID `18306389412`).

### Generation 2
- A replacement controller started on a separate hosted runner with a new process, TLS certificate, and Cloudflare Quick Tunnel endpoint.
- It downloaded and restored the generation-1 SQLite artifact, then published rendezvous generation 2.
- All eight worker jobs reconnected and authenticated again. Each worker log contained two registration records, one per controller generation.
- The pool returned to four active and four standby workers online.
- The four generation-1 task results remained completed with unchanged digests.
- A new task, `pool-fp4-after-controller-takeover`, completed on `pool-worker-4`, attempt 1, with SHA-256:
  `520a689157bc8f346fae00633df51667c09c1b42629ca37a5cb6a112400776d7`.
- The controller emitted `MATRIXFLOW_CONTROLLER_TAKEOVER_PASS`.

## Implementation recorded on the qualification branch

The executable implementation is in the verified source branch:
- `experiments/hardware_pool/pool_manager.py` — SQLite-backed worker/task state, role balancing, lease handling, and idempotent completion.
- `experiments/hardware_pool/pool_fabric.py` — authenticated worker control protocol over MatrixFlow's existing reverse-link/MuxTunnel transport; rendezvous generation polling and reconnect.
- `experiments/hardware_pool/test_controller_restart.py` — persisted task state, lease recovery, and worker rejoin tests.
- `experiments/hardware_pool/test_pool_manager.py` — duplicate completion and conflict tests.
- `.github/workflows/matrixflow-eight-worker-pool.yml` — two separate controller jobs and eight worker jobs.
- `docs/hardware/MATRIXFLOW_EIGHT_WORKER_AUTONOMOUS_POOL.md` and `experiments/hardware_pool/README.md` — detailed protocol, qualification history, and operational boundaries.

Source branch tree: [matrixflow-hardware-pool-remote-v2](https://github.com/pirateal/MatrixFlow/tree/matrixflow-hardware-pool-remote-v2).  
Exact tested commit: [34e2f8012808fb5521cf64e144d45a64178d6648](https://github.com/pirateal/MatrixFlow/commit/34e2f8012808fb5521cf64e144d45a64178d6648).

## Architecture and safety boundaries

- Reuses MatrixFlow's authenticated outbound reverse-link, pinned inner TLS, and MuxTunnel; it does not add a separate worker network.
- Worker control messages are bound to the identity authenticated by the reverse-link session.
- Cloudflare Quick Tunnel provides temporary reachability only; it is not the worker identity authority or task scheduler.
- No Tailscale, arbitrary shell, arbitrary TCP proxy, or remote host command execution is introduced.
- Task completion is idempotent for the same authenticated worker and identical result; conflicting duplicate results are rejected.
- Rejoining workers are role-rebalanced so the pool remains within four active and four standby slots.

## Important production limitation

The SQLite database crossed the hosted-runner boundary through a GitHub Actions artifact retained for one day. This proves controller replacement and state restoration for this qualification, but it does **not** prove indefinite persistence, a production database service, or a replicated journal. Hosted runner disks are ephemeral.

Before treating this as production infrastructure, MatrixFlow still needs:
1. A production-grade durable external state backend or replicated journal.
2. Repeated controller replacement and worker cycling tests over longer outages.
3. Durable lease expiry/recovery and replay/idempotency tests under abrupt process and network failures.
4. Automated runner acquisition/replacement and permanent service ingress/lifecycle.

## Integration note

The feature branch contains substantially more history than can safely be merged wholesale into the current `main` branch. The comparison at preparation time showed the branches had diverged (`main` was 357 commits ahead of the feature branch's merge base, while the feature branch was 1,853 commits ahead). Therefore this main-branch change intentionally preserves the milestone and exact source provenance without importing unrelated history. The implementation must be ported/integrated as a separately reviewed change after its networking dependencies are reconciled with current `main`.

Do not merge the entire `matrixflow-hardware-pool-remote-v2` branch into `main` as a shortcut.
