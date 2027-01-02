# MatrixFlow HyperCloud Typed MicroVM Profile

**Branch:** `matrixflow-hypercloud-virtualization-v1`  
**Implementation:** `experiments/hypercloud/qemu_microvm.py`  
**Unit tests:** [run 53136883605](https://github.com/pirateal/MatrixFlow/actions/runs/53136883605)  
**End-to-end execution:** [run 53136818546](https://github.com/pirateal/MatrixFlow/actions/runs/53136818546)

## Purpose

Provide a small, typed, bounded execution boundary between a future HyperCloud VM scheduler and QEMU. The profile is deliberately restrictive while we qualify the runtime.

The same command builder is used by the x86-64 and ARM64 disk-persistence workflow. It launched two separate QEMU guest processes per architecture; the first wrote to a virtual disk and the second verified the data after restart.

## Supported profile fields

Every field is required. Unknown fields are rejected.

| Field | Allowed values / bounds |
|---|---|
| `vm_id` | 1–48 safe ASCII letters, digits, dot, underscore or hyphen |
| `architecture` | `x86_64` or `aarch64`; must match host |
| `vcpus` | 1–2 |
| `memory_mb` | 128–1024 |
| `kernel_path` | Existing regular file |
| `initramfs_path` | Existing regular file |
| `disk_path` | Existing raw file, 1 MiB–2 GiB |
| `acceleration` | `tcg` or `kvm` |
| `timeout_seconds` | 1–300 |
| `network` | `none` by default; or a typed QEMU user-mode profile exposing only the allowlisted `echo` TCP service on guest port 19391, forwarded to a selected host port bound to `127.0.0.1` |

KVM requests fail closed unless `/dev/kvm` is an accessible character device. TCG is the only mode qualified on the current GitHub-hosted runners.

The builder selects the architecture-specific QEMU binary, machine type, serial console and virtio block device. It constructs a list of arguments and invokes QEMU without a shell. Arbitrary QEMU arguments, shell commands, host filesystem mounts and cross-architecture guest execution are not accepted. The optional guest network profile uses QEMU user networking with `restrict=on`, one explicitly allowlisted guest service, and `hostfwd` bound only to `127.0.0.1`. It does not create a host bridge, TAP device, public listener, or unrestricted guest egress. `network=none` remains the default.

## Usage

Create a JSON specification with the required fields, then inspect the generated command:

```bash
python3 experiments/hypercloud/qemu_microvm.py --spec vm.json
```

Dry-run is the default. To actually launch the VM, the operator must explicitly pass:

```bash
python3 experiments/hypercloud/qemu_microvm.py --spec vm.json --execute
```

The process is bounded by the profile's wall-clock timeout. The current profile is a local worker execution primitive; it is not yet exposed to the remote controller.

## Qualification results

### Unit tests

Workflow run [53136883605](https://github.com/pirateal/MatrixFlow/actions/runs/53136883605) passed on both Ubuntu x86-64 and ARM64:
- 12/12 unit tests passed on x86-64.
- 12/12 unit tests passed on ARM64.

Tests cover architecture-specific command construction, no-network defaults, unknown field rejection, invalid network mode, resource bounds, path validation, cross-architecture rejection and fail-closed KVM selection.

### End-to-end disk and lifecycle tests

Workflow run [53136818546](https://github.com/pirateal/MatrixFlow/actions/runs/53136818546) passed on both architectures using the typed profile and `--execute`:
- x86-64 guest wrote the marker, powered off, restarted and read the marker back.
- ARM64 guest did the same.
- Both used QEMU TCG, one vCPU, 256 MiB RAM and a 16 MiB virtio disk.
- The guest had no network device.

### Guest-service networking qualification

[Run 53269453414](https://github.com/pirateal/MatrixFlow/actions/runs/53269453414) passed on Ubuntu x86-64 and ARM64. Each runner booted an architecture-matched BusyBox guest under QEMU TCG, brought up a private guest interface, and started the fixed TCP echo service on guest port 19391. QEMU exposed that service only on a dynamically selected `127.0.0.1` host port with user networking restricted. The existing authenticated reverse-TCP/MuxTunnel worker session then routed traffic to the other worker's guest service in both directions. Both returned payloads were byte-exact and SHA-256 verified.

The controller measured 4,194,448 application bytes (2,097,224 request + 2,097,224 response) over 0.618523 seconds: **6.467 MiB/s aggregate controller-relayed application goodput**. The two streams individually measured 3.273 and 3.322 MiB/s. This includes relay, TLS/WebSocket, MuxTunnel and guest service overhead; it is not NIC line rate. The test exercises each VM as a remote TCP service endpoint, with the worker bridge initiating the requests; it does not yet prove a guest process can initiate a connection through the overlay.

## Not yet implemented

- Controller authentication/authorization and VM request API for opt-in guest-service policy.
- Worker-side durable guest-service inventory and route leases bound to VM identity.
- Persistent disk provisioning from MatrixFlow DistributedStorageVolume.
- Guest filesystem and full distro image qualification.
- Guest-originated traffic through the overlay, dynamic VM service registration from durable VM inventory, and route revocation on VM stop/lease loss.
- Multiple concurrent guests, density limits and host resource reservations.
- Long-running VM supervision, restart recovery and runner-cycle persistence.
- KVM acceleration on a worker that exposes accessible `/dev/kvm`.

Do not advertise this as a production VM service yet. The next step is to integrate the typed profile with a worker-local lifecycle adapter and a controller-issued, schema-validated VM lease. That integration must preserve the existing worker registry, authenticated transport and scheduler.
