# MatrixFlow Cross-OS Qualification

**Development branch:** `matrixflow-multi-os-kvm-qualification-v1`  
**Scope:** native and virtualized operating-system portability tests for the existing CPU-only MatrixFlow worker runtime.  
**No changes are merged to `main`.**

## Completed Linux guest qualification

Debian 12, Ubuntu 24.04.5 LTS and Fedora Cloud 45 passed full-system QEMU/KVM boot/provisioning and the in-guest MatrixFlow runtime suite.

- OS/KVM benchmark workflow: [53274465455](https://github.com/pirateal/MatrixFlow/actions/runs/53274465455)
- MatrixFlow runtime in-guest workflow: [53274889966](https://github.com/pirateal/MatrixFlow/actions/runs/53274889966)

Each guest passed 14 Python tests, the 53-task deterministic compute suite, native C11 FP4 fabric build, exhaustive LUT2/ALU/MF4-0 correctness, and six scalar-versus-bit-sliced checksum comparisons.

## Expanded operating-system matrix

The following workflows have been added and are awaiting their first completed runs:

### Native GitHub-hosted OS runners

Workflow: [`.github/workflows/matrixflow-cross-os-native.yml`](../../.github/workflows/matrixflow-cross-os-native.yml)

| OS target | Runner | Intended qualification |
|---|---|---|
| macOS 26 Apple Silicon | `macos-26` | Python worker tests, two-worker FP4 dispatch, native Clang FP4 C build and checksum validation |
| macOS 26 Intel | `macos-26-intel` | Same tests on Intel macOS |
| Windows Server 2025 | `windows-2025` | Python worker tests, inventory and two-worker FP4 dispatch |

macOS 26 runner labels and architectures are taken from the current GitHub-hosted runner documentation. These are native macOS jobs, not macOS guests nested inside Linux KVM. GitHub does not support nested virtualization on its ARM64 macOS runners.

### Full-system KVM guests

Workflow: [`.github/workflows/matrixflow-bsd-illumos-kvm.yml`](../../.github/workflows/matrixflow-bsd-illumos-kvm.yml)

| OS target | Kernel family | Image and qualification |
|---|---|---|
| FreeBSD 15.2 | FreeBSD / BSD | Official FreeBSD BASIC-CLOUDINIT UFS qcow2 image; NoCloud/nuageinit SSH provisioning; Python worker tests and native C test if a compiler is available |
| OpenIndiana Hipster 2026.10 | illumos / Solaris-derived | Official OpenIndiana cloud image; NoCloud metadata-agent SSH provisioning; Python worker tests and native C test if a compiler is available |

The OpenIndiana image is the official 7 November 2026 cloud image, pinned to SHA-256 `cd56ca63763b48ded9563fd029719390321193bf209ef9c9fa2c1821697875bc`. Its official build notes describe the 8 GiB raw disk, NoCloud CD-ROM metadata, SSH key injection, network-config v1, and QEMU virtio devices.

**Terminology:** OpenIndiana is an illumos distribution with Solaris heritage. It is not Oracle Solaris. A separate Oracle Solaris 11.4 qualification is a later target and must use Oracle's official distribution and comply with its download and licensing terms.

## Acceptance and interpretation

A target is not considered passed merely because its workflow was created or its VM booted. The report must distinguish:

1. OS boot and kernel identification.
2. SSH and metadata provisioning.
3. Python availability and MatrixFlow worker test results.
4. Native C compiler availability and C correctness results.
5. Two-worker local dispatch and deterministic output correctness.

A platform without a native C compiler may pass the Python worker qualification but must be reported as native-C unqualified. A platform that fails inventory probing must not be described as fully hardware-inventory portable even if compute tests pass.

The current worker's hardware inventory implementation reads Linux `/proc` and `/sys` paths. On non-Linux systems those details may be absent. The first cross-OS pass tests graceful operation and compute portability; a later portability change should add native OS inventory providers for macOS, Windows, FreeBSD and illumos rather than pretending Linux paths are universal.

## Later candidates

After these runs, consider OpenBSD, NetBSD, DragonFly BSD, Oracle Solaris 11.4, and additional CPU architectures. Add targets in small batches and require repeatable guest boot plus the same deterministic task/checksum suite before calling them supported.
