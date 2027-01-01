# MatrixFlow Hypercloud demo

This is the first runnable Hypercloud operations surface. It is a **read-only live
observer**, not a simulated topology and not yet the complete Hypercloud control
plane.

## Launch

From the repository root on Ubuntu x86-64 or ARM64:

```bash
python3 experiments/hypercloud/server.py --host 0.0.0.0 --port 8787
```

Open `http://SERVER_ADDRESS:8787/`. For a local-only session use
`--host 127.0.0.1`. The JSON telemetry endpoint is `/api/status`.

Configure the actual MatrixFlow state locations with:

```bash
MATRIXFLOW_POOL_DB=/path/to/pool.sqlite3
MATRIXFLOW_STORAGE_ROOT=/path/to/storage/nodes
```

Or pass `--pool-db` and `--storage-root`. The pool database must use the
schema created by `experiments/hardware_pool/pool_manager.py`. Storage root
contains one directory per node, each with the `index.sqlite3` created by
the distributed storage implementation.

## Evidence rules

* Worker rows come from the live HardwarePool SQLite database. A worker is
  considered online only while its heartbeat is within 45 seconds.
* Task counts and recent events are read from the same pool database.
* Storage nodes are discovered from actual per-node blob index databases.
* The routed-device and agent-service adapters are intentionally reported as
  `not_connected` until those systems expose authenticated live telemetry.
* Missing databases produce `unavailable`; no example workers, links, task
  counts, storage replicas or AI services are invented.
* The dashboard is read-only. It cannot submit tasks, execute commands, mutate
  workers or change storage.

The first release is deliberately safe to expose only on a trusted development
network. Add authentication, TLS termination, CSRF protections for future
write APIs, and network policy before any public deployment.

## Tests

```bash
python3 -m unittest discover -s experiments/hypercloud -p 'test_*.py' -v
```

The tests create temporary SQLite databases and verify that telemetry is
derived from real records and that missing services remain visibly unavailable.

## Next integration stages

1. Connect the dashboard to the authenticated routed-device session and route
   registry telemetry.
2. Add storage placement and replica-health metadata from the storage volume.
3. Add a task submission API that uses HardwarePool leases and an allowlisted
   MatrixFlow FP4 worker capability (no arbitrary shell execution).
4. Run a real multi-worker FP4 job, verify its output, replicate the result and
   retrieve it from a different replica.
5. Add authenticated operator controls only after the read-only view and
   authorization model are qualified.


## Continuous integration

The `MatrixFlow Hypercloud Demo` workflow runs the telemetry contract tests on hosted Ubuntu x86-64 and ARM64 workers and checks that the launch page includes its live API and evidence disclosure.
