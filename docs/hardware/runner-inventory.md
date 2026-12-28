# MatrixFlow Hardware Resource Registry

**Probe evidence:** GitHub Actions run [#52214339499](https://github.com/pirateal/MatrixFlow/actions/runs/52214339499), 7/7 jobs completed successfully on 2026-12-28.

This is a measured inventory of runner environments assigned to this repository. CPU names and resource figures are guest-visible. They do not prove dedicated bare-metal ownership, exclusive access to the host, or a stable hardware SKU across future jobs.

## Verified runner profiles

| Profile | Runner label | OS / ISA | Observed CPU | Exposed resources | Status |
|---|---|---|---|---:|---|
| ubuntu-x64-standard | `ubuntu-latest` | Linux / x86-64 | Intel Xeon 6975P-C or Xeon Platinum 8573C (varied between assignments) | 4 logical CPUs, 16 GB | Verified |
| ubuntu-arm64-standard | `ubuntu-24.04-arm` | Linux / AArch64 | ARM Neoverse-N2 or Neoverse-V3 (both observed on different assignments) | 4 CPUs, 16 GB | Verified |
| ubuntu-x64-slim | `ubuntu-slim` | Linux container / x86-64 | AMD EPYC 7763 | 1 CPU, 5 GB | Verified |
| windows-x64-standard | `windows-latest` | Windows Server / x86-64 | AMD EPYC 9V74 | 4 logical CPUs, 16 GB | Verified |
| windows-arm64-standard | `windows-11-arm` | Windows 11 / AArch64 | Not reliably captured | Not reliably captured | Partial |
| macos-arm64 | `macos-latest` | macOS / AArch64 | Apple M1 virtualized guest | 3 CPUs, 7 GB | Verified |
| macos-intel-x64 | `macos-15-intel` | macOS / x86-64 | Intel Core i7-8700B | 4 CPUs, about 14 GB | Verified |

The machine-readable source of truth is [runner_catalog.json](../../experiments/runner_probe/runner_catalog.json).

## Cache and instruction-set observations

The probe collected OS-visible cache and CPU-feature information. Examples reported by the probe included:

- Intel Xeon guest: L1 data and L2/L3 cache sizes varied with the exposed CPU model; L3 reports ranged broadly (roughly 260–480 MB aggregate in the probe output).
- Neoverse-N2 (earlier probe): 64 KB L1 data and 1 MB L2 per core were reported; a 128 MB L3 figure was also exposed.\n- Neoverse-V3 (run 52215873429): 256 KiB L1 data and instruction per core, 12 MiB L2 per core, and 96 MiB shared L3 were reported. The same run exposed SVE, SVE2, I8MM and BF16.\n- Intel Xeon 6975P-C (run 52215873429): 48 KiB L1 data, 64 KiB L1 instruction, 2 MiB L2 and 480 MiB shared L3 were reported; the guest had 2 cores / 4 threads. CPUID exposed AMX-TILE, AMX-INT8 and AMX-BF16 hardware support, but the current dispatcher deliberately does not mark AMX usable until per-thread OS permission is implemented.
- Intel Core i7-8700B: 32 KB L1 instruction and data, 256 KB L2 and 12 MB L3.
- Apple M1 guest: OS reported 192 KB L1 instruction, 128 KB L1 data and 12 MB L2; no L3 was reported.

**Measurement caution:** cache values may be per-core, per-cluster or aggregate depending on the OS reporting interface. They are inventory clues, not a guarantee that a benchmark's data fits in a particular cache. Confirm cache behaviour with controlled working sets, affinity where available, hardware performance counters where exposed, and latency curves. Feature flags should be checked at runtime before dispatching specialised instructions.

## OS and architecture coverage

The probe verified Linux x86-64 and AArch64, Windows x86-64, macOS x86-64 and Apple Silicon AArch64. Recent per-run inventory showed that the ubuntu-24.04-arm label can deliver Neoverse-N2 or Neoverse-V3, and ubuntu-latest can vary between Intel Xeon models. Windows ARM64 was assigned but its detailed CPU query timed out. Other Ubuntu and macOS image versions may be available as GitHub-hosted labels, but are not considered verified by this report until this repository probes them.

## Larger runners and GPUs: not part of verified pool

GitHub documents larger-runner families with higher CPU/RAM configurations and some GPU options. They require eligible organisation/plan configuration and explicit provisioning. The published examples are **not** evidence that this repository can currently request them. The standard-runner probe did not verify an accessible CUDA GPU. GPU work remains disabled in the runner selector until a GPU runner is actually provisioned and probed.

## Project-type scheduling policy

Use the manual workflow `.github/workflows/matrixflow-hardware-select.yml` to select a project type. Set runner profile to `auto` to select the preferred machine automatically, or override it to run the same workload on a different profile. Each workflow run deliberately requests one machine to avoid starting unnecessary operating systems. For broad comparisons, dispatch separate runs for each selected profile.

| Project type | Preferred profile(s) | Purpose |
|---|---|---|
| `inventory` | Ubuntu x64 standard | Capture CPU, OS, memory, cache and feature flags |
| `native-cpu` | Ubuntu x64, Ubuntu ARM64 | Portable C11 correctness and throughput |
| `cache` | Ubuntu x64, Ubuntu ARM64 | Working-set latency/throughput and cache-counter experiments |
| `portability` | Windows x64, macOS Intel, macOS ARM64 | ABI, compiler and OS compatibility |
| `arm-simd` | Ubuntu ARM64 | Runtime-gated NEON/SVE/SVE2 experiments |\n| `apple-silicon` | macOS ARM64 | Apple Silicon ABI and portability checks |\n| `intel-macos` | macOS Intel x64 | Intel macOS compatibility |\n| `amd-x86` | Ubuntu x64 slim | AMD EPYC baseline and low-cost smoke tests |\n| `low-memory` | Ubuntu x64 slim | Small-memory behaviour |\n| `windows-arm64` | Windows ARM64 (partial) | Re-probe and Windows ARM compatibility; CPU identity still pending |

Start with one runner profile per experiment. Run cross-platform comparisons as deliberate, separate dispatches so each machine's startup and cost are explicit. Keep Windows ARM64 in inventory/re-probe mode until CPU details and a repeatable native toolchain are confirmed.

## Next milestones

1. Re-probe Windows ARM64 and capture the full JSON artifact.
2. Add native C smoke tests on Ubuntu x64 and Ubuntu ARM64 first.
3. Add a cache working-set microbenchmark with explicit size/stride profiles and optional performance counters.
4. Add Windows/macOS portability jobs only when the project type needs them.
5. Add a hardware capability registry consumed by the MatrixFlow scheduler; never infer support from a runner label alone.
6. Later, add separate-worker packet tests. Same-process packet tests do not establish network or RDMA capability.


## Runtime ISA capability probe

The repository now includes `experiments/runner_probe/matrixflow_cpu_features.h/.c`. It provides a reusable C API and JSON probe that distinguishes raw processor features from features that the OS has enabled for user-space execution. The core Linux runner workflow compiles and runs it on x86-64 and ARM64 and validates the JSON report before saving it as an artifact.

On x86, the detector checks CPUID plus XCR0 state before marking AVX, AVX2, FMA or AVX-512 usable. AMX is intentionally kept unavailable to the dispatcher until the required thread-level OS permission path is implemented. On Linux ARM64, it uses `getauxval(AT_HWCAP/AT_HWCAP2)` to identify NEON, SVE/SVE2, I8MM and BF16 where the kernel exposes those capabilities. This is safer than dispatching solely from a CPU model string or a compile-time target flag.

Artifacts are named `cpu-features-ubuntu-latest` and `cpu-features-ubuntu-24.04-arm` in the corresponding workflow run. Each report includes the architecture, hardware feature bits, OS-usable feature bits, XCR0 and relevant OS state. Feature detection is not yet a SIMD implementation; it is the foundation for selecting one safely.


## First cache working-set experiment

A short C11 cache/memory baseline is now implemented in experiments/cache/. It runs 13 power-of-two working sets from 4 KiB to 16 MiB and records two independent measurements:

- dependent random-index pointer-chase latency (median ns/load);
- sequential-scan throughput (median decimal GB/s).

The profile uses three repeats and a fixed 16 MiB sequential read target per repeat. It is run on the same Ubuntu x86-64 and ARM64 workers already used for native C and ISA feature tests, so it adds measurement time without adding a separate macOS or Windows machine startup. JSON is saved as cache-results-ubuntu-latest and cache-results-ubuntu-24.04-arm.

These measurements are exploratory. Working-set size is not a claim of guaranteed cache residency; latency transitions are evidence to investigate, not definitive cache-capacity boundaries. The next refinement is to correlate the latency curve with per-level cache topology, CPU affinity and available performance counters, then compare MatrixFlow's three memory representations using the same access contract.

## Packed-FP4 SIMD baseline

The first packed two-nibble arithmetic primitive now has scalar, AVX2, AVX-512 and NEON paths. Its measured correctness and throughput results are recorded in [fp4-simd-baseline-2026-12-28.md](fp4-simd-baseline-2026-12-28.md). Important semantic distinction: the current operation is two-digit base-16 addition with carry from the low nibble to the high nibble, not two independent FP4 lane additions. A lane-wise primitive with separate carry flags is the next operator to validate.


## Independent FP4 lane arithmetic

The packed-FP4 SIMD module now supports both base-16 carry-propagating addition and independent FP4 lane addition with separate carry flags. The independent-lane operator passed exhaustive input-pair and tail tests on AMD EPYC x86-64 (AVX2) and Arm Neoverse-N2 (NEON). Its throughput and exact per-runner fingerprints are documented in [fp4-independent-lane-baseline-2026-12-28.md](fp4-independent-lane-baseline-2026-12-28.md).


## ARM SVE implementation and comparison

The runtime-dispatched FP4 kernel now has both NEON and SVE backends on Linux/AArch64. The workflow builds the SVE implementation as a separate target-specific object, links it weakly, and only dispatches to it when runtime feature detection confirms SVE is usable. Both NEON and SVE remain available for A/B comparison on the same machine. The Neoverse-N2 runner passed the exhaustive tests for scalar, NEON and SVE. The measured performance comparison is documented in the ARM SVE/NEON comparison report for 2026-12-28.

## ADD4 instruction integrated into all three computer representations

The shared native C and Python reference engines now include ADD4, an instruction that independently adds both packed FP4 lanes and writes separate lane carry flags. All 65,536 source-byte pairs passed for FP4-packed, hexadecimal-matrix and multidimensional register storage on x86-64 and ARM64. The test and measurement boundaries are documented in the three-computer ADD4 verification report for 2026-12-28.


## VADD4: SIMD-backed batch instruction in all three computers

VADD4 now gathers two memory ranges from each computer representation, runs independent FP4-lane addition through the runtime-selected SIMD backend, and writes the sum and carry ranges back through that representation's own memory accessors. It passed on Intel Xeon x86-64 with AVX-512 and Arm Neoverse-N2 with SVE. The three representations produced identical VADD4 state checksums on both platforms. Full measurements, hardware fingerprints and artifacts are recorded in the VADD4 integrated three-computer report dated 2026-12-28.
