# MatrixFlow Hypercloud demo

This is the first runnable Hypercloud operations surface. It is a **read-only live
observer**, not a simulated topology and not yet the complete Hypercloud control
plane.

## External AI gateway (tested, not publicly deployed)

A separate scoped API is implemented in `ai_gateway.py`. It binds to loopback
only, authenticates each AI with its own bearer token, enforces scopes, and
accepts only fixed MatrixFlow task types. Tasks are stored in a local SQLite
queue; they are **not yet dispatched to a live runner**. The gateway has no
shell endpoint and no GitHub workflow-dispatch endpoint.

Run the isolated gateway locally:

```bash
python3 experiments/hypercloud/ai_gateway.py
```

Provision a distinct credential for each AI (the token is printed once; keep
it private and never commit the identity file):

```bash
python3 experiments/hypercloud/provision_ai_identity.py research-agent
```

The identity file is written to `var/hypercloud/ai_identities.json` with
mode 0600 and contains token hashes, not plaintext credentials. The default
gateway address is `http://127.0.0.1:8787`; it is intentionally loopback-only.
Do not change it to a public bind. Cloudflare Tunnel, a DNS hostname, external
authentication, and a runner-side task executor must be configured and tested
before giving an AI a public address or production credential.

Security tests:

```bash
python3 -m unittest discover -s experiments/hypercloud -p 'test_ai_gateway.py' -v
```

The AI gateway and fixed CPU task-executor unit tests pass on GitHub Actions. The production Cloudflare Worker + D1 dispatch path is implemented in `cloudflare/hypercloud/` but not deployed yet. The public API will dispatch a fixed runner workflow through a dedicated GitHub App; the AI itself receives no GitHub credential. Deployment and operator setup: [Cloudflare deployment guide](../../docs/hypercloud/HYPERCLOUD_CLOUDFLARE_DEPLOYMENT.md).

## Launch the local observer

From the repository root on Ubuntu x86-64 or ARM64. **Do not expose this legacy dashboard server directly to the public Internet**: its read-only GET routes are unauthenticated and its VM control API uses a single shared token. Use the separate scoped AI gateway for external integrations.

```bash
python3 experiments/hypercloud/server.py --host 127.0.0.1 --port 8787
```

Open `http://127.0.0.1:8787/`. The JSON telemetry endpoint is `/api/status`.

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

## Elastic worker pool

Hypercloud can now promote registered warm standby workers when the durable task
queue reaches a configurable backlog threshold, then return to the baseline
active capacity after the queue and all leases remain empty for an idle window.

The pool lifecycle is:

- `active`: eligible to claim new task leases.
- `draining`: cannot claim new tasks, but may complete already-issued leases.
- `standby`: remains registered/connected but cannot claim tasks until promoted.

The active target and pool limits are recorded in the same HardwarePool SQLite
database. The elastic controller reuses the existing worker table, task leases,
and event log; it creates no second worker registry.

### Run the elastic demo

From the repository root:

```bash
python3 experiments/hypercloud/elastic_demo.py
```

The demo creates eight explicitly simulated worker records in a temporary
database, moves from 4 active + 4 standby to 8 active, runs a fixed allowlisted
FP4 vector-add workload through the real pool claim/complete path, verifies
every result, and returns to 4 active + 4 standby. This validates pool policy
and lifecycle transitions, not remote CPU execution across eight machines.

### Enable automatic scaling in the dashboard process

```bash
python3 experiments/hypercloud/server.py \
  --host 127.0.0.1 --port 8787 \
  --pool-db /path/to/pool.sqlite3 \
  --enable-elastic-scaling \
  --base-active-workers 4 \
  --max-active-workers 8 \
  --scale-up-queue-threshold 4 \
  --scale-down-idle-seconds 30
```

The supervisor polls the existing pool database every two seconds by default.
A backlog of four queued tasks triggers promotion toward the configured maximum.
When both queued and leased task counts remain zero for the idle window, the
target returns to the baseline. A ten-second scale cooldown prevents rapid
reversals. The Hypercloud task submission facade also evaluates the scale-up
policy immediately after enqueueing work.

**Important boundary:** standby workers must already be registered and
authenticated on the existing MatrixFlow fabric. Promotion changes their
eligibility to claim tasks; standby does not suspend the operating system or
terminate the worker process. Offline runner/VM acquisition and actual
power-down/deprovisioning require a separately authenticated infrastructure
provider adapter and are not implemented by this milestone. Keep the dashboard
bound to localhost unless authentication and TLS are configured externally.

### Elastic tests

```bash
python3 -m unittest discover -s experiments/hardware_pool -p 'test_elastic_scaler.py' -v
python3 -m unittest discover -s experiments/hypercloud -p 'test_*.py' -v
```


## Experimental VM capability

The isolated `matrixflow-hypercloud-virtualization-v1` branch now qualifies QEMU TCG microVM execution on the existing Ubuntu x86-64 and ARM64 hosted runners.

Verified milestones:
- Minimal same-architecture Linux guest boot and clean shutdown: [workflow 53136108838](https://github.com/pirateal/MatrixFlow/actions/runs/53136108838).
- Virtio raw-disk write, QEMU stop/restart and guest readback: [workflow 53136395467](https://github.com/pirateal/MatrixFlow/actions/runs/53136395467).
- Typed, bounded QEMU microVM profile with no shell passthrough or guest networking: [workflow 53136883605](https://github.com/pirateal/MatrixFlow/actions/runs/53136883605).
- Actual queued VM create, worker image resolution, guest boot marker, manager recreation/recovery and queued stop on both architectures: [workflow 53138891081](https://github.com/pirateal/MatrixFlow/actions/runs/53138891081).
- Durable command queue, image catalogue validation and authenticated pool RPC tests: [workflow 53138781197](https://github.com/pirateal/MatrixFlow/actions/runs/53138781197).
- Authenticated VM dashboard API, central VM inventory and launch/stop controls: [workflow 53139502552](https://github.com/pirateal/MatrixFlow/actions/runs/53139502552).
- Live VM heartbeat, worker-loss reconciliation, and end-to-end queued guest lifecycle on x86-64 and ARM64: [workflow 53141393179](https://github.com/pirateal/MatrixFlow/actions/runs/53141393179).

Implementation and qualification notes:
- [Virtualization architecture](../../docs/hypercloud/HYPERCLOUD_VIRTUALIZATION_ARCHITECTURE.md)
- [QEMU TCG guest qualification](../../docs/hypercloud/HYPERCLOUD_QEMU_TCG_QUALIFICATION.md)
- [Virtio disk persistence qualification](../../docs/hypercloud/HYPERCLOUD_QEMU_DISK_QUALIFICATION.md)
- [Typed microVM profile](../../docs/hypercloud/HYPERCLOUD_MICROVM_PROFILE.md)
- [Remote VM manager, worker command path, health reconciliation and disk checkpoint/restore](../../docs/hypercloud/HYPERCLOUD_MICROVM_MANAGER.md)
- Stopped-VM checkpoint command: `vm_disk_checkpoint.py` plus authenticated queue/API/dashboard integration; exports verified chunks into the source worker's existing BlobStore. `vm_checkpoint_replication.py` is automatically driven by the pool controller's background reconciler, which verifies and replicates completed checkpoints to two online peers (preferring standby workers). The dashboard now displays verified replica receipts and peer health. Qualification: [full x86-64/ARM64 run 53144592699](https://github.com/pirateal/MatrixFlow/actions/runs/53144592699), 110 tests per architecture.
- Minimal worker image builder: `build_busybox_vm_image.sh` (same-architecture BusyBox guest; optional fixed TCP echo service for the restricted QEMU guest-network profile).

**Important limitations:** this is TCG software emulation, not KVM acceleration. The qualification installs QEMU inside disposable CI jobs; it does not permanently install a hypervisor into a long-lived worker. The current guest is a minimal kernel/BusyBox environment, and VM disks are local to a runner job. Full guest OS images, persistent worker storage across runner cycling, automatic controller-scheduled restore/boot, durable guest-service inventory and guest-originated overlay traffic remain future work. Initial opt-in guest-service networking is qualified over the authenticated worker relay. Stopped-VM export/restore and the authenticated worker checkpoint command are implemented. The controller automatically replicates checkpoints to two other online workers and records verified receipts. Automatic restore/boot scheduling remains in development. This proves cross-worker replication while those workers are alive, not persistence across a full runner-recycling event. Remote create/stop command delivery and bearer-authenticated dashboard controls are implemented, but require an enabled worker and a pre-provisioned local image catalogue. The main branch is untouched.


## Public AI access preparation

The current dashboard is **not safe to expose directly to the public Internet**:
its read-only GET endpoints are unauthenticated and the VM control API uses one
shared bearer token. Do not publish port 8787 as-is.

The public AI access architecture, security boundaries, Cloudflare Tunnel
topology, per-AI identity model, and deployment prerequisites are documented in
[HYPERCLOUD_PUBLIC_AI_ACCESS.md](../../docs/hypercloud/HYPERCLOUD_PUBLIC_AI_ACCESS.md).
This is a design/preflight milestone only; no public hostname, tunnel, SSH
login, or AI credential has been deployed yet. The selected operating model is
on-demand ephemeral GitHub-hosted runner sessions behind Cloudflare Tunnel,
not a persistent server. Each session ends when its Actions job ends, and
runner-local state is discarded. See the access design for the lifecycle and
security requirements.

### Runner hardware preflight

Manually run
`.github/workflows/matrixflow-hypercloud-runner-preflight.yml` from the Actions
tab. It inventories Ubuntu 24.04 x86-64 and ARM64 runners, reports CPU, memory,
disk, image and Python details, and verifies the architecture. It is manual-only,
read-only, requires no secrets, and does not expose a tunnel or network service.



## Eight-worker network fabric and VM networking integration

The eight-worker internal-network qualification passed on [run 53267390815](https://github.com/pirateal/MatrixFlow/actions/runs/53267390815): four Ubuntu x86-64 and four Ubuntu ARM64 runners joined through the existing authenticated reverse-TCP/MuxTunnel fabric. All eight authenticated, and each worker exchanged two concurrent SHA-256-verified streams with its paired opposite-architecture worker. The controller received all 16 reports, verifying 4,194,864 bytes of application payload. The bridge now records per-stream elapsed time and controller-side aggregate application goodput; the independent eight-worker one-MiB-per-stream bandwidth run is queued as [run 53268208831](https://github.com/pirateal/MatrixFlow/actions/runs/53268208831). The 7.862 MiB/s local four-worker preflight result is a same-runner software-path baseline, not remote network bandwidth. Workflow: [HyperCloud Eight-Worker Authenticated Network Fabric](../../.github/workflows/matrixflow-hypercloud-eight-worker-fabric-v3.yml).

The VM guest profile remains `network=none` by default. The initial opt-in guest service path passed on x86-64 and ARM64 in [run 53269453414](https://github.com/pirateal/MatrixFlow/actions/runs/53269453414): both QEMU guests exposed a fixed echo service only through loopback host forwarding, and the existing authenticated MuxTunnel routed traffic to the remote guest in both directions. Aggregate controller-relayed application goodput was 6.467 MiB/s over 4,194,448 verified application bytes. This is a service-endpoint qualification, not guest-originated overlay traffic or a maximum-bandwidth test. Durable VM command/API policy, route registration/revocation and dashboard controls remain next. Do not bridge guests onto the public host network or expose VM ingress through Cloudflare yet. See [eight-worker fabric and VM networking integration plan](../../docs/hypercloud/HYPERCLOUD_EIGHT_WORKER_FABRIC.md) and [typed microVM profile](../../docs/hypercloud/HYPERCLOUD_MICROVM_PROFILE.md).


## Persistent warm experiment lab

The first CPU-only warm model/runtime slot prototype is documented in [`docs/hypercloud/HYPERCLOUD_WARM_EXPERIMENT_LAB.md`](../../docs/hypercloud/HYPERCLOUD_WARM_EXPERIMENT_LAB.md). It adds a SHA-256-addressed local model cache and named `llama-server` slots that remain running until explicitly stopped. It is designed to run on a persistent worker/guest disk under the existing worker lease and private MatrixFlow routes. The resident proxy daemon, multi-worker model distribution, VM environment provisioning and persistent-host deployment are still follow-on integration work.
