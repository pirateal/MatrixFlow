# MatrixFlow TCG Guest Profiling — First Instrumentation Experiment

Status: profiler implementation added; hosted qualification in progress. The first attempt compiled the plugin and both guest binaries, but Ubuntu's packaged `qemu-user` binaries rejected `-plugin` because that build did not include plugin support. The workflow now builds pinned QEMU 8.2.2 user-mode TCG from source with `--enable-plugins`; the corrected x86-64 and ARM64 jobs are running. No profiler pass is claimed yet.

## Scope

This experiment validates that a QEMU TCG plugin can observe real translated guest basic blocks on both host architectures. It runs a statically linked guest userspace workload for the opposite architecture:

- x86-64 host runs an AArch64 guest executable with `qemu-aarch64`.
- ARM64 host runs an x86-64 guest executable with `qemu-x86_64`.

This is real cross-ISA TCG user-mode execution, **not** a full guest operating system or a full-system VM. The purpose is to qualify the profiling/instrumentation seam before adding a system guest image, guest kernel, device model, or MatrixFlow execution backend.

## Instrumentation

`matrixflow_tcg_profile.c` registers QEMU's translation-block translation callback and a per-vCPU TB execution callback. It records each translated block's guest virtual address, guest instruction count and execution count, then writes JSONL records at QEMU exit. A summary estimates executed guest instructions as the sum of translated-block instruction counts multiplied by block executions.

The estimate is a dynamic basic-block instruction count; it does not represent host instructions, cycles, or a direct performance metric. Translation-block records may include code translated but never executed; the execution count distinguishes these.

## Guest workload

`guest_workload.c` performs a deterministic integer-heavy, memory-touching workload with a fixed four-million-iteration loop and prints a checksum. The workflow validates both guest completion and non-empty plugin output.

## Workflow

`.github/workflows/matrixflow-tcg-real-guest-profile.yml` runs on Ubuntu x86-64 and ARM64. It builds the plugin for the host architecture and statically cross-compiles the guest workload for the opposite architecture. QEMU 8.2.2 is built from its pinned source tag with plugin support enabled; the public plugin header comes from that same source checkout. This avoids relying on distro `qemu-user` build options.

## What a pass proves

- QEMU user-mode TCG executes the opposite-architecture guest workload on each host.
- The plugin loads and receives translation-block and execution callbacks.
- The recorded execution counts and guest instruction estimates are nonzero.
- Both host architectures can produce a comparable block-profile artifact.

## What it does not prove

- Full-system guest boot or device-model correctness.
- MatrixFlow has replaced or accelerated TCG.
- A performance improvement. Plugin instrumentation adds overhead, and these runs are for profile shape/correctness, not benchmarking.
- That an identical guest virtual address denotes identical code across hosts or runs.

## Next step after a clean run

Use the profile to identify hot, pure integer blocks, then build a version-pinned differential harness that compares the existing MatrixFlow FP4 operation subset against scalar guest-state semantics. Only later consider a QEMU-internal execution backend patch. Keep unsupported operations on TCG.
