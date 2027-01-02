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


## KVM hardware benchmark expansion — 2027-01-02

A separate isolated branch, `matrixflow-kvm-hardware-benchmark-v1`, adds the next qualification layer without changing `main` or the existing cross-OS branch.

New workflow: [`.github/workflows/matrixflow-kvm-hardware-bench.yml`](../../.github/workflows/matrixflow-kvm-hardware-bench.yml)

The first hardware matrix uses full-system Ubuntu 24.04 guests with verified `/dev/kvm`, QEMU hardware acceleration, host CPU passthrough, virtio block and network devices, and these resource profiles:

| Guest profile | vCPU topology | RAM |
|---|---:|---:|
| Small | 1 | 1 GiB |
| Medium | 2 | 2 GiB |
| Large | 4 | 4 GiB |

Each guest records its visible CPU, memory and block-device inventory, then measures CPU (sysbench), memory throughput (sysbench), random mixed virtio-disk I/O (fio), and guest-to-host-forwarded virtio networking (iperf3). Reports are uploaded as workflow artifacts. Results are pending; no performance result is claimed until the workflow completes.

The FreeBSD 15.2 guest in run [53275739248](https://github.com/pirateal/MatrixFlow/actions/runs/53275739248) successfully booted under hardware KVM and passed SSH/OS identification, but provisioning failed because the default `freebsd` account lacked privilege to invoke `pkg`. The isolated benchmark branch corrects this to use `sudo pkg install`; this is a provisioning failure, not a KVM boot failure. OpenIndiana was still provisioning when this entry was written.

Benchmark interpretation: guest-visible resources and benchmark scores are virtual-machine measurements. They must be interpreted alongside host runner CPU/RAM limits and must not be represented as bare-metal hardware performance. Host CPU passthrough improves guest feature visibility but is not a portable CPU ABI; QEMU's documented named CPU models are a separate compatibility test.


### First hardware-matrix execution notes

The initial matrix run [53276555325](https://github.com/pirateal/MatrixFlow/actions/runs/53276555325) exposed a QEMU command-line defect before guest boot: the serial backend was written as `file=` rather than QEMU's `file:` character-device syntax. This was corrected in commit `c347b5118cfef57b4510f9db1333a8dd9809686d`, and a corrected matrix run [53276628803](https://github.com/pirateal/MatrixFlow/actions/runs/53276628803) is now running. The initial 2-vCPU job is therefore a harness failure, not a measured guest performance failure.

The original FreeBSD guest attempt confirmed that the official FreeBSD 15.2 image boots under hardware KVM and accepts SSH; package installation then failed due to missing privilege. The sudo correction is included in this branch, and the new BSD/illumos run [53276597036](https://github.com/pirateal/MatrixFlow/actions/runs/53276597036) is running.

A separate existing KVM NUMA probe on branch `matrixflow-kvm-numa-64c-100g-lab-v1` completed successfully in [run 53276497368](https://github.com/pirateal/MatrixFlow/actions/runs/53276497368). Its report is deliberately qualified: a 64-vCPU/1-GiB KVM probe failed its QMP assertion; a sparse 64-vCPU/100-GiB four-node NUMA VM passed the QMP probe but was paused before guest instructions executed; ARM64 and RISC-V TCG smoke probes passed as emulation only. The host had 4 vCPUs and about 16 GiB RAM. Sparse 100-GiB addressable guest RAM is not 100 GiB resident physical RAM, and the TCG architecture probes are not native KVM performance results. A separate Debian 64-vCPU/100-GiB full guest boot run has also been started (run [53276630486](https://github.com/pirateal/MatrixFlow/actions/runs/53276630486)); its result is pending.
