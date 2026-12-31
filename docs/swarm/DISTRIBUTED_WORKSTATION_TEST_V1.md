# MatrixFlow Distributed Workstation — Test Environment v1

## Goal

Provide one desktop/server-like entry point to the existing MatrixFlow hardware
pool. The controller owns the interactive workstation session and a persistent
workspace; remote workers contribute authenticated compute capacity through
the existing reverse-link and multiplexed transport.

This is an isolated experiment based on
`matrixflow-ai-swarm-workstation-v2`. It does not modify `main`.

## Current MVP in this branch

- `experiments/hardware_pool/workstation_cli.py`: the `mf` command-line entry
  point for controller status, worker inventory, task counts, workspace
  initialization, file listing and an interactive controller shell.
- `experiments/hardware_pool/test_workstation_cli.py`: local tests using a
  temporary SQLite pool and synthetic worker inventory.
- Workspace layout: `projects/`, `inbox/`, `results/`, `packages/` and
  `scratch/`.
- Reuses `HardwarePool` and its SQLite database; no second scheduler or
  networking stack is created.

## Try it

From the repository root:

```bash
export PYTHONPATH=experiments/hardware_pool
python3 experiments/hardware_pool/workstation_cli.py --db /tmp/mf-pool.sqlite3 init
python3 experiments/hardware_pool/workstation_cli.py --db /tmp/mf-pool.sqlite3 status
python3 experiments/hardware_pool/workstation_cli.py --db /tmp/mf-pool.sqlite3 nodes
python3 experiments/hardware_pool/workstation_cli.py --db /tmp/mf-pool.sqlite3 jobs
python3 experiments/hardware_pool/workstation_cli.py --db /tmp/mf-pool.sqlite3 files
python3 experiments/hardware_pool/workstation_cli.py --db /tmp/mf-pool.sqlite3 shell
```

Set `MATRIXFLOW_WORKSPACE` to choose a different workspace directory, or pass
`--workspace PATH`. Set `MATRIXFLOW_POOL_DB` to choose the controller's pool
database, or pass `--db PATH`.

Run the tests:

```bash
PYTHONPATH=experiments/hardware_pool python3 -m unittest experiments.hardware_pool.test_workstation_cli -v
```

## Important execution boundary

`mf shell` is an ordinary interactive shell on the controller machine. It is
not a remote shell and does not silently fan commands out to workers. Install
software on the controller using its normal operating-system package manager
and administrator permissions.

Remote execution is a separate capability: it must be dispatched as an
authenticated, leased task over MatrixFlow's existing worker protocol, with
per-task resource limits, an explicit execution profile, bounded output,
workspace staging and result checksums. Do not implement it by exposing SSH,
an arbitrary reverse proxy, or an unrestricted shell endpoint on every worker.

## Next implementation milestones

1. **Workspace transport:** stage immutable input bundles to workers and return
   checksummed outputs; persist manifests and results outside ephemeral runners.
2. **Remote process runtime:** add a default-deny execution capability with
   explicit command profiles, timeouts, CPU/memory/disk limits and bounded logs.
3. **Interactive remote sessions:** terminal attach/detach through an
   authenticated MuxTunnel stream, with controller-mediated authorization.
4. **Application services:** register Python environments, compilers, Ollama
   and other services against dedicated workers; report endpoints and health.
5. **Desktop UI:** turn the existing Swarm Deck into a workstation with
   terminal, files, jobs, services and resource views.
6. **Durability:** replace short-lived hosted-runner storage/artifacts with a
   persistent workspace and controller journal before claiming production use.

## Qualification status

This is a controller-side CLI and local test harness. It does not yet prove
remote shell execution, cross-runner shared filesystem semantics, persistent
storage, or a production desktop. Those are explicit next milestones, not
implied by a green local test.
