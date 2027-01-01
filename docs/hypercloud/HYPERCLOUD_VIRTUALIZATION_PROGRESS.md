# HyperCloud Virtualization — Initial Qualification Results

**Date:** 2027-01-01  
**Branch:** `matrixflow-hypercloud-virtualization-v1`  
**Workflow:** `MatrixFlow HyperCloud Virtualization Probe`  
**Run:** [53134870606](https://github.com/pirateal/MatrixFlow/actions/runs/53134870606)  
**Result:** success on both Ubuntu architectures

## Test results

The read-only probe and seven unit tests ran on each runner. Both jobs completed successfully and uploaded JSON capability artifacts.

| Evidence | Ubuntu x86-64 | Ubuntu ARM64 |
|---|---:|---:|
| Runner image | ubuntu-24.04 | ubuntu-24.04-arm |
| Architecture | x86_64 | aarch64 |
| Reported memory | ~16.76 GB | ~16.72 GB |
| CPU virtualization flags | vmx | none reported |
| `/dev/kvm` present | yes | no |
| `/dev/kvm` character device | yes | no |
| `/dev/kvm` accessible to job | no | no |
| Matching QEMU system binary | no | no |
| libvirt client/socket | no | no |
| Qualified mode | unavailable | unavailable |
| Unit tests | 7/7 passed | 7/7 passed |

### Interpretation

- The x86-64 hosted runner exposes a KVM character device but does not permit the workflow process to access it. The `vmx` CPU flag alone is not sufficient to launch KVM guests.
- The ARM64 hosted runner does not expose `/dev/kvm`. Installing QEMU cannot create the missing host KVM capability.
- Neither runner has a matching QEMU system emulator or libvirt client/socket preinstalled.
- Both remain fully usable as ordinary HyperCloud compute workers. VM capability is an optional worker capability and must not affect ordinary worker health.
- No hypervisor packages were installed and no host settings or services were changed by this qualification.

## Workflow evidence

Run `53134870606` completed with conclusion `success`:
- x86-64 job: seven unit tests passed; host probe succeeded; JSON artifact uploaded.
- ARM64 job: seven unit tests passed; host probe succeeded; JSON artifact uploaded.

The artifacts are named:
- `hypercloud-virtualization-x86_64`
- `hypercloud-virtualization-aarch64`

The initial workflow and a subsequent code-correction run also passed. The final qualification above uses commit `3af698007dac5de6e761f5c5faf908c28949dfbd`.

## Decision

Do not proceed directly to persistent KVM/libvirt VM hosting on the current GitHub-hosted workers. The observed runner constraints do not support that claim.

Proceed with a disposable QEMU TCG experiment:
1. Install QEMU system packages only inside a temporary CI job.
2. Use trusted minimal guest images, architecture-matched first.
3. Boot with strict CPU, memory, disk and wall-clock limits.
4. Verify a serial-console boot marker and clean shutdown.
5. Report TCG software emulation distinctly from KVM.
6. Do not persist guests on cycling runners or expose guest networking.

If TCG smoke tests pass, HyperCloud can demonstrate short-lived emulated VMs within existing runners. A KVM-backed VM service remains blocked unless an existing worker environment actually exposes accessible `/dev/kvm` and a matching QEMU/libvirt runtime.

## Safety and scope

This qualification is read-only. It did not install packages, load modules, modify kernel settings, create virtual bridges, start guests or change the existing worker service. No changes were made to `main`; no pull request or merge was created.
