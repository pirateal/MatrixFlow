# MatrixFlow hot guest-block differential prototype

Date: 2027-01-02
Branch: `matrixflow-native-kvm-vmm-v1`

## Evidence from the completed Capstone-enabled QEMU profile

Workflow [53261579329](https://github.com/pirateal/MatrixFlow/actions/runs/53261579329) passed on x86-64 and ARM64. The downloadable profile artifacts are:

- x86-64 host / AArch64 guest: `matrixflow-tcg-profile-ubuntu-24.04`
- ARM64 host / x86-64 guest: `matrixflow-tcg-profile-ubuntu-24.04-arm`

Both guest programs returned checksum `12129079218313585676`. The profile recorded 1,059 translated blocks / 4,047,452 block executions for the AArch64 guest and 1,282 translated blocks / 4,053,743 block executions for the x86-64 guest. All instruction disassembly strings in the artifacts are non-empty.

The dominant loop block executed 3,999,999 times on each guest ISA.

### Dominant AArch64 guest block (PC 0x400670)

The block contains 17 instructions. Its dataflow includes a xorshift sequence, byte masks, indexed loads/stores, integer additions, compare and conditional branch. Memory operations mean the entire block is not eligible for the initial MatrixFlow prototype.

### Dominant x86-64 guest block (PC 0x4017a0)

The block contains 22 instructions. It likewise contains xorshift operations, byte extraction, additions, indexed memory updates, compare and conditional branch. It is not eligible as a whole for the first MatrixFlow prototype.

## Selected initial MatrixFlow subgraph

The first executor deliberately handles only the pure integer arithmetic subgraph:

- `x0 ^= x0 << 13`
- `x0 ^= x0 >> 7`
- `x1 = ((w0 & 0xff) + 17) & 0xff`
- `x0 ^= x0 << 17`
- `x3 = x0 ^ x2`

This subgraph uses the existing `experiments/emulator_overlay/matrixflow_tcg_fp4_adapter.c` implementation. It is not a new FP4 evaluator. The harness keeps the values bit-sliced across the sequence, and compares all three outputs against scalar 64-bit reference semantics across 64 independent lanes.

The harness does not yet implement the guest block's loads/stores, architectural flags, branch, exceptions or PC advancement. Therefore it is a differential test of a real profiled block's arithmetic subgraph, **not** a complete guest instruction-block executor and not a QEMU/KVM integration.

## Reproduction

From the repository root:

```sh
cd experiments/hypercloud/tcg_profile
cc -O2 -std=c11 -Wall -Wextra -Werror -pedantic \
  -o matrixflow-guest-block-differential matrixflow_guest_block_differential.c
./matrixflow-guest-block-differential --iterations 2000
./matrixflow-guest-block-differential --iterations 10000
```

Each iteration validates 64 lane states. The test is run on both x86-64 and ARM64 GitHub-hosted runners. The full Native VMM software qualification is run in the same workflow.

## Interpretation

A passing test establishes exact bit-vector output equivalence for the selected arithmetic subgraph on the tested host architectures. It does not establish end-to-end speedup, complete guest architectural-state equivalence, or transparent fallback. Packing, unpacking, dispatch and memory/flag handling must be included in subsequent integration and benchmark work.

## Adapter validation finding

The first differential qualification exposed an existing undefined shift in the adapter's `MF_MOVI` implementation: it shifted a 32-bit `unsigned` by bit positions above 31 while filling a 64-bit output word. The scalar reference defines `MOVI` as a zero-extended 32-bit immediate, so the adapter now explicitly clears output bits 32–63. This correction is in commit `f65e76a8f2c1bdcb932a2ff73db07c120f29a01c`.

The initial x86-64 CI run failed on this real mismatch; the ARM64 run passed because the undefined shift happened to compile differently. The corrected harness passed on both x86-64 and ARM64 in [completion run 53262136655](https://github.com/pirateal/MatrixFlow/actions/runs/53262136655). It runs the adapter's 14-operation randomized differential preflight for 64 iterations (57,344 lane cases), then checks the selected hot-block subgraph at 2,000 and 10,000 iterations with 64 lanes each. The selected subgraph matched scalar reference outputs on both hosts.

## Qualification evidence

Run `53262136655` also passed the current Native VMM software qualification on both host architectures:

- strict C build and Native VMM self-test;
- mock KVM execution and ABI validation;
- ASan/UBSan mock-control execution;
- VM/RAM/memory-slot/vCPU lifecycle and control protocol tests;
- Python client and service-profile tests;
- end-to-end control test, with KVM guest execution explicitly skipped where the hosted runner lacked usable `/dev/kvm`.

The E2E marker was `MATRIXFLOW_NATIVE_VMM_E2E_LIMITED control=ok kvm=unavailable guest=not-executed` on these ordinary hosted jobs. This is not a real-KVM pass; the separate privileged hosted x86-64 run remains the evidence for real KVM guest execution. The completion workflow is being expanded to run the complete `make test` suite, including protocol fuzz targets.

## Bounded no-KVM software runner

Added `matrixflow_guest_runner.py` for an explicit `qemu-tcg-user` backend. It launches a guest Linux ELF under the pinned QEMU user-mode TCG executable, preserves stdout/stderr and exit status, enforces a timeout, and reports `scope=linux-user-process` plus `kvm_used=false`. Unit tests cover backend identity and nonzero guest exit propagation. The profiling workflow now runs the same deterministic four-million-iteration guest under this wrapper without `/dev/kvm`.

This is a useful no-KVM guest-process execution fallback, **not** a full-system VM fallback: it relies on the host Linux kernel for syscalls and does not boot a guest kernel or provide virtual devices. The Native VMM KVM service remains a separate bare-metal micro-guest path. A unified full-system KVM/TCG backend for the same guest image remains future work.
