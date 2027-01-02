# MatrixFlow TCG Guest Profiling — First Instrumentation Experiment

Status: **qualified on Ubuntu x86-64 and ARM64 hosted runners**. QEMU 8.2.2 user-mode TCG was built from source with plugin support; both opposite-architecture guest workloads completed and the plugin emitted validated profiles.

## Scope

This experiment validates that a QEMU TCG plugin can observe real translated guest basic blocks on both host architectures. It runs a statically linked guest userspace workload for the opposite architecture:

- x86-64 host runs an AArch64 guest executable with `qemu-aarch64`.
- ARM64 host runs an x86-64 guest executable with `qemu-x86_64`.

This is real cross-ISA TCG user-mode execution, **not** a full guest operating system or a full-system VM. The purpose is to qualify the profiling/instrumentation seam before adding a system guest image, guest kernel, device model, or MatrixFlow execution backend.

## Qualified run

Workflow: [MatrixFlow real-guest TCG profiling, Capstone/disassembly run 53261579329](https://github.com/pirateal/MatrixFlow/actions/runs/53261579329)  
Commit tested: `13a04d81b850ab8a85dc2c9ab6f31500b8d117d7`  
Result: completed successfully; both jobs passed.

- `ubuntu-24.04` x86-64 host → AArch64 guest: 1,282 translated TBs, 4,053,743 TB executions, estimated 88,205,676 guest instructions.
- `ubuntu-24.04-arm` ARM64 host → x86-64 guest: 1,061 translated TBs, 4,047,316 TB executions, estimated 68,154,948 guest instructions.
- Both guests printed `MATRIXFLOW_GUEST_OK rounds=4000000 checksum=12129079218313585676`.
- All translated TBs in these two profiles were executed at least once.
- In both profiles the single hottest TB executed 3,999,999 times (the fixed four-million-iteration loop body). The top ten TBs accounted for approximately 99.3% of all TB executions. This gives us a sharply concentrated hot region for the next analysis stage.

Artifacts were uploaded by the workflow:
- `matrixflow-tcg-profile-ubuntu-24.04` — x86-64 host / AArch64 guest.
- `matrixflow-tcg-profile-ubuntu-24.04-arm` — ARM64 host / x86-64 guest.

These counts are profile observations, not speed measurements. The guest instruction total is estimated by multiplying each TB's guest instruction count by its execution count. It is not host instruction count, CPU cycles, or a performance result. The two guest ISAs are different, so their TB counts and instruction totals should not be compared as if they were the same program implementation.

## Instrumentation

`matrixflow_tcg_profile.c` registers QEMU's translation-block translation callback and a per-vCPU TB execution callback. It records each translated block's guest virtual address, guest instruction count and execution count, then writes JSONL records at QEMU exit.

The first attempt used Ubuntu's packaged `qemu-user`; that binary did not include plugin support. The workflow was corrected to build pinned QEMU 8.2.2 from source with `--enable-plugins`. The corrected build and plugin execution passed on both host architectures.

## Guest workload

`guest_workload.c` performs a deterministic integer-heavy, memory-touching workload with a fixed four-million-iteration loop and prints a checksum. Both guest binaries produced the same expected checksum.

## What a pass proves

- QEMU user-mode TCG executes the opposite-architecture guest workload on each host.
- The plugin loads and receives translation-block and execution callbacks.
- Recorded execution counts and guest instruction estimates are nonzero.
- Both host architectures can produce a comparable block-profile artifact.
- The hot-block distribution is highly concentrated for this workload.

## What it does not prove

- Full-system guest boot or device-model correctness.
- MatrixFlow has replaced or accelerated TCG.
- A performance improvement. Plugin instrumentation adds overhead, and these runs are for profile shape/correctness, not benchmarking.
- That an identical guest virtual address denotes identical code across hosts or runs.
- That the hot loop is eligible for MatrixFlow execution; instruction semantics and side effects have not yet been classified.

## Next step

Extend the plugin to capture per-instruction disassembly (or instruction bytes with a versioned decoder) for the hottest TBs. Classify the hot loop's operations and side effects, then build a version-pinned differential harness comparing the existing MatrixFlow FP4 operation subset against scalar guest-state semantics. Keep unsupported operations on TCG. Only after exact state equivalence is established should we prototype an execution handoff.

## Explicit no-KVM fallback runner

The workflow now also invokes the same deterministic guest ELF through `experiments/hypercloud/tcg_profile/matrixflow_guest_runner.py`. This wrapper explicitly identifies the backend as `qemu-tcg-user`, labels its scope `linux-user-process`, reports `kvm_used=false`, and propagates the guest exit code. The wrapper's unit tests and the live QEMU invocation are part of the current cross-architecture workflow.

This provides a bounded guest-process fallback on hosts without `/dev/kvm`; it is not a full-system VM fallback and does not boot a guest kernel. See `MATRIXFLOW_GUEST_BLOCK_DIFFERENTIAL.md` for the boundary between this runner, Native KVM and the experimental MatrixFlow arithmetic subgraph.
