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


## Native macOS and Windows results — 2027-01-02

The native runner matrix has begun to pass:

| Native OS | Evidence run | Python tests | Native FP4 C | Two-worker FP4 dispatch | Result |
|---|---|---:|---|---|---|
| macOS 26 Intel | [53275415669](https://github.com/pirateal/MatrixFlow/actions/runs/53275415669) | 14/14 | Clang build and six checksum pairs passed | pass | Pass |
| macOS 26 Apple Silicon | [53275658326](https://github.com/pirateal/MatrixFlow/actions/runs/53275658326) | 14/14 | Clang build and six checksum pairs passed | pass | Pass |
| Windows Server 2025 | [53275719955](https://github.com/pirateal/MatrixFlow/actions/runs/53275719955) | 14/14 | Not attempted in this first Windows pass | pass | Pass |

macOS Intel and Apple Silicon both produced the same six scalar/bit-sliced checksums as the Linux guests. Windows passed the complete Python worker/compute tests and the two-worker FP4 dispatch smoke test. Windows native C is deliberately not marked passed; the initial Windows qualification is Python runtime portability only.

The first Windows checkout attempt exposed a repository filename containing a colon, which Windows cannot materialize. The workflow was corrected to package only the portable worker source on Linux and transfer it as an artifact to the Windows runner. The subsequent Windows run passed. This preserves the repository content without renaming or modifying the original file.

## BSD and Solaris-derived guest status

The FreeBSD 15.2 and OpenIndiana Hipster 2026.10 (illumos) KVM jobs are still being debugged. The first FreeBSD attempt exposed a difference in the official checksum manifest format; the parser was corrected to support FreeBSD's `SHA256 (filename) = digest` format and a rerun is underway. OpenIndiana uses its official NoCloud metadata-agent image; its first guest boot/provisioning attempt remains in progress and is not yet counted as a pass.

OpenIndiana is an illumos distribution with Solaris heritage, not Oracle Solaris itself. Oracle Solaris 11.4 remains a separate future qualification requiring the official Oracle distribution and license-compliant access.
