# MatrixFlow HyperCloud Remote MicroVM Control

**Branch:** `matrixflow-hypercloud-virtualization-v1`  
**Worker manager:** `experiments/hypercloud/microvm_manager.py`  
**Worker adapter:** `experiments/hypercloud/vm_worker.py`  
**Controller queue:** `experiments/hypercloud/vm_control.py`

## Implemented architecture

The existing HardwarePool database remains the control-plane source of truth. The VM feature adds command and instance tables to that database; it does not create a second worker registry.

```text
Dashboard operator
  | HTTPS/local HTTP + bearer token
  v
HyperCloud server.py
  | typed create/stop request
  v
HardwarePool SQLite database
  | durable vm_commands + vm_instances
  v
Existing authenticated MuxTunnel pool-control stream
  | worker identity taken from authenticated Mux source
  v
Worker VM command poller
  | image_id + bounded resource profile only
  v
Worker-local image catalogue
  | immutable kernel/initramfs/base disk
  v
Private writable disk clone + MicroVmManager
  | fixed QEMU argv, no shell, no guest networking
  v
QEMU guest
  | lifecycle result over authenticated control stream
  v
Controller VM inventory + dashboard
```

## Controller command queue

`VmCommandQueue` adds:
- idempotent `request_id` handling;
- typed create and stop operations;
- x86-64/ARM64 guest architecture filtering;
- optional worker affinity;
- bounded vCPU, memory, accelerator and VM lifetime fields;
- lease tokens, lease expiry and bounded claim attempts;
- worker identity supplied by the authenticated control-stream handler, never by request JSON;
- durable command events and result records;
- a controller-side `vm_instances` registry updated only after a worker reports a successful create/stop.

The worker cannot submit QEMU flags, shell commands or host paths. Create requests name an image ID and resource limits. The worker resolves the image ID against its local catalogue and creates a separate writable disk copy for each VM.

## Worker execution

The worker-side executor accepts only:
- `create`: image ID, guest architecture, vCPU count, RAM, accelerator and lifetime;
- `stop`: VM ID.

Image IDs are restricted safe identifiers. Kernel, initramfs and base disk files must be regular non-symlink files inside the configured image directory. The disk is cloned to the worker VM state directory. The QEMU manager enforces its own host resource reservations, process identity checks, bounded stop and timeout supervisor.

VM command polling is opt-in on the worker process:

```bash
python3 experiments/hardware_pool/pool_fabric.py worker \
  --worker-id pool-worker-1 \
  --enable-vm-execution \
  --vm-image-root /var/lib/matrixflow/vm-images \
  --vm-state-root /var/lib/matrixflow/vms \
  --vm-database /var/lib/matrixflow/vms.sqlite3 \
  --vm-log-root /var/log/matrixflow/vms
```

The worker must also receive the normal authenticated pool connection arguments/environment required by the existing worker runtime. Keep these paths on persistent local storage for a long-lived worker. GitHub-hosted runner filesystems are ephemeral.

Build the included minimal demonstration guest on the worker (run as root because the initramfs contains device nodes):

```bash
# x86-64 worker:
sudo apt-get install qemu-system-x86 busybox-static cpio gzip

# ARM64 worker: use qemu-system-arm instead of qemu-system-x86.
sudo apt-get install qemu-system-arm busybox-static cpio gzip

sudo bash experiments/hypercloud/build_busybox_vm_image.sh \
  busybox-minimal /var/lib/matrixflow/vm-images 64M
```

Each image directory has this layout:

```text
/var/lib/matrixflow/vm-images/
  busybox-minimal/
    kernel
    initramfs
    disk.raw
```

The image must match the worker architecture. The builder uses that worker's installed Linux kernel and a static BusyBox initramfs. The base disk is copied before launch, so each VM receives a private writable disk. This minimal demonstration guest boots and emits a serial marker, but has no SSH service, guest networking or interactive console yet. A full Linux distribution image builder/importer and cloud-init/SSH provisioning path are still future work.

## Live VM health reconciliation

The VM-enabled worker periodically sends a path-free inventory over the existing authenticated Mux pool-control stream. The worker identity is taken from the authenticated stream; any worker ID included in an RPC payload is ignored.

The controller validates each VM ID, state and disk-size field, then updates only VM records owned by that worker. A VM known to the controller but missing from the worker's complete local manager inventory is marked `lost`. Unknown VM IDs are ignored and cannot create or take ownership of controller records.

The controller stores `worker_seen_at` for each VM. Dashboard telemetry reports `reachable`, `unreachable` (no VM heartbeat for more than 90 seconds), or `unknown` (no heartbeat has yet been recorded). A stale running VM is displayed as `unreachable`, rather than continuing to appear healthy. A subsequent worker heartbeat can reconcile it back to `running` or `stopped`.

Heartbeats are sent by VM-enabled workers whether their pool role is active or standby, so an existing guest remains observable if the worker's scheduling role changes.

## Dashboard VM controls

The existing dashboard now provides:
- bearer-token field held only in page memory (not localStorage);
- VM create form with image ID, architecture, vCPU, RAM, accelerator, lifetime and optional worker affinity;
- durable command queue status;
- central VM inventory with worker and resource metadata;
- stop controls for running instances;
- stopped-VM checkpoint controls;
- verified checkpoint inventory showing source VM/image, guest architecture, replica peers, peer online/role state, disk size and digest prefix.

Enable the write API by setting a strong secret in the environment of the dashboard process:

```bash
export MATRIXFLOW_VM_API_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
python3 experiments/hypercloud/server.py --host 127.0.0.1 --port 8787 \
  --pool-db /var/lib/matrixflow/pool.sqlite3
```

Enter that token in the dashboard's VM control section. The server enables the write API only for tokens at least 32 characters long. Without a valid environment token, all VM write requests are disabled (HTTP 503). Missing or incorrect bearer tokens are rejected (HTTP 401). Targeted creates must name an online active worker with a matching architecture; stop requests must match a controller-registered running VM and its owning worker. The API accepts only typed JSON payloads and rejects unknown fields. Keep the dashboard bound to localhost or place it behind an authenticated HTTPS access layer; do not expose the control endpoint publicly without access protection.

## Qualification evidence

### Actual QEMU guest through queued worker commands

[Workflow 53138891081](https://github.com/pirateal/MatrixFlow/actions/runs/53138891081) passed on Ubuntu x86-64 and ARM64. Each architecture:
1. Builds a minimal same-architecture kernel/initramfs guest and base disk.
2. Enqueues a typed create command in SQLite.
3. Claims the command as an authenticated worker identity.
4. Resolves the local image ID and clones a private VM disk.
5. Starts a real QEMU TCG guest and observes a guest-userspace serial marker.
6. Recreates the manager/executor and recovers the live VM from persisted process identity.
7. Enqueues and claims a stop command, stops the guest and records the final result.

Both jobs emitted `MATRIXFLOW_HYPERCLOUD_REMOTE_VM_COMMAND_START_GUEST_RECOVER_STOP_PASS`.

### Queue, worker and authenticated transport tests

[Workflow 53138781197](https://github.com/pirateal/MatrixFlow/actions/runs/53138781197) passed on both architectures: durable queue tests, image-catalogue validation, authenticated pool RPC command claim/complete and existing manager lifecycle tests.

[Workflow 53139010451](https://github.com/pirateal/MatrixFlow/actions/runs/53139010451) additionally qualified the controller-side VM inventory updates on create and stop.

### Dashboard API and inventory

[Workflow 53139502552](https://github.com/pirateal/MatrixFlow/actions/runs/53139502552) passed on both architectures, including read-only telemetry, bearer-token API tests, VM command listing and static launch-control checks.

## Current limitations — not yet a turnkey production VM service

Qualified:
- QEMU TCG guest boot on x86-64 and ARM64;
- typed worker-local create/stop;
- durable command leases over the existing authenticated pool stream;
- private writable disk cloning from a local image catalogue;
- controller-side VM inventory and dashboard create/stop/checkpoint controls;
- manager recovery after process recreation within a persistent worker host;
- worker heartbeat and loss reconciliation;
- stopped-VM checkpoint command using the worker's existing BlobStore;
- automatic controller replication to two online storage peers through authenticated Mux storage streams, with verified acknowledgements and SQLite receipts.

Not yet qualified:
- full distribution image creation/import and cloud-init/SSH access;
- VM disk and process survival across GitHub runner recycling;
- durable VM disk/process survival across full runner recycling (replication is qualified between live workers, but the worker storage lifecycle itself must persist);
- guest networking, routed overlay integration and inbound access;
- KVM acceleration on GitHub-hosted runners;
- multi-VM density, hostile-guest isolation and production security hardening;
- live migration or cross-architecture migration.

**Important:** CI proves the software path and guest boot under disposable QEMU TCG runners. To launch a useful VM from a long-lived HyperCloud deployment, install QEMU on an eligible persistent worker, provision a matching image directory, enable `--enable-vm-execution`, configure the shared controller database and bearer token, then verify the worker is online. A dashboard command is marked running only after the worker reports success.

Main remains untouched. No merge has been made.

## Stopped-VM checkpoint command and storage replication

The authenticated worker command queue now supports `checkpoint` for a controller-confirmed stopped VM. The dashboard exposes a Checkpoint action only for stopped instances, and the bearer-token API accepts `POST /api/vms/checkpoint` with `request_id`, `vm_id`, and `target_worker` (plus optional `chunk_size`). The API checks the registered owner and active worker before enqueueing. Completed replication receipts are exposed in `/api/vms` and `/api/status`; the dashboard shows each replica peer's observed availability and role.

`VmWorkerExecutor` executes the command using `experiments/hypercloud/vm_disk_checkpoint.py`. The manager must confirm the VM is stopped; the disk must be a regular non-symlink file inside the worker's private VM state root. The exporter stores SHA-256-verified immutable chunks in that worker's existing BlobStore and returns a path-free receipt.

The new `experiments/hypercloud/vm_checkpoint_replication.py` provides a controller-side `VmCheckpointReplicator`. The `pool_fabric` controller starts a background supervisor that discovers online worker Mux storage streams, prefers standby peers, verifies checkpoint metadata and source integrity, replicates to two distinct storage nodes, waits for end-to-end SHA-256 acknowledgements, and records an idempotent receipt in the shared controller SQLite database. If there are not enough peers, it defers and retries.

**Qualification:** [full workflow 53144592699](https://github.com/pirateal/MatrixFlow/actions/runs/53144592699) passed 110 tests per architecture, including controller-driven replication to two standby storage nodes, full digest verification, and checkpoint replica dashboard telemetry. The replicas are on separate worker storage nodes, but this does not yet prove persistence after all GitHub runners recycle. Automatic restore/boot and failover scheduling remain future work.

