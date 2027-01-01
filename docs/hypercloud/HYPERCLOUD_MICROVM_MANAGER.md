# MatrixFlow HyperCloud Worker-Local MicroVM Manager

**Branch:** `matrixflow-hypercloud-virtualization-v1`  
**Manager:** `experiments/hypercloud/microvm_manager.py`  
**Lifecycle qualification:** [run 53137691272](https://github.com/pirateal/MatrixFlow/actions/runs/53137691272)  
**Dashboard qualification:** [run 53137970148](https://github.com/pirateal/MatrixFlow/actions/runs/53137970148)

## Implemented lifecycle boundary

The worker-local manager wraps the typed QEMU profile with:
- start, status, list and stop operations;
- a durable `virtual_machines` table in SQLite;
- VM identity tags and process identity checks before signaling;
- process-group isolation and graceful stop, with bounded kill fallback;
- an enforced wall-clock lifetime using the coreutils `timeout` supervisor;
- host-wide vCPU, memory and virtual-disk reservation limits;
- serial output captured in a VM-specific log;
- recovery of a running QEMU process from a newly constructed manager instance using the stored PID plus process command-line identity.

The database can be the same SQLite file already used by HardwarePool. This adds a VM table, not a second worker registry. The manager itself exposes no network listener and must only be invoked by an authenticated local adapter.

## End-to-end lifecycle evidence

Workflow run [53137691272](https://github.com/pirateal/MatrixFlow/actions/runs/53137691272) passed on Ubuntu x86-64 and ARM64:
1. Build a minimal same-architecture guest kernel/initramfs and a local disk image.
2. Start a long-lived QEMU TCG guest through `MicroVmManager.start()`.
3. Wait for a serial-console marker emitted from guest userspace.
4. Construct a fresh manager instance over the same SQLite database.
5. Recover the running guest using the recorded PID and tagged VM identity.
6. Stop the guest through the new manager and verify the stopped state.

Both architecture jobs emitted `MATRIXFLOW_HYPERCLOUD_MICROVM_MANAGER_START_RECOVER_STOP_PASS`.

The guest is intentionally minimal and has no network device. This qualifies process lifecycle on current hosted runners, not production VM isolation or KVM acceleration.

## Dashboard integration

The existing read-only Hypercloud status API now reads the `virtual_machines` table if it exists and exposes sanitized metadata:
- VM ID and state;
- guest architecture;
- vCPU and memory allocation;
- acceleration mode;
- creation/update timestamps and last exit code.

It deliberately omits host filesystem paths and log paths. The dashboard adds a VM count and an inventory table. When the registry table is absent, the dashboard says `not_configured`; it does not fabricate an empty running VM service.

Dashboard test run [53137970148](https://github.com/pirateal/MatrixFlow/actions/runs/53137970148) passed on both architectures, including read-only telemetry tests and static dashboard checks.

## Current boundary

Implemented:
- typed QEMU profile and command builder;
- worker-local QEMU lifecycle manager;
- shared SQLite VM metadata table;
- local process recovery and stop;
- read-only dashboard inventory;
- x86-64 and ARM64 TCG guest boot and disk persistence qualification.

Not implemented yet:
- controller-issued VM commands or VM scheduling across remote workers;
- authenticated VM create/stop API;
- VM request queue/lease protocol over the existing pool fabric;
- persistent VM disks across GitHub runner recycling;
- full guest distribution images and filesystem qualification;
- guest networking and integration with the existing routed overlay;
- multi-VM density and host isolation qualification;
- accessible KVM acceleration on hosted runners.

## Next step: controller-to-worker lifecycle integration

The next milestone should extend the existing authenticated MuxTunnel/pool-control stream with a typed VM command poll/report operation. The worker identity must continue to come from the authenticated session, not from a caller-supplied field. The controller should issue only schema-validated VM profiles; workers should execute them through this local manager and return lifecycle events.

Do not expose QEMU flags, shell commands, raw host paths or a general-purpose remote shell through the controller. VM disk provisioning and image delivery must be solved before remote create requests can be useful. Main remains untouched and no merge has been made.
