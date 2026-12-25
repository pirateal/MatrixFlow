# RTL verification and generic synthesis results

## Optional external-memory backend validation — 2026-12-25

The CPU can now select an external single-outstanding ready/valid memory backend while retaining the internal inferred array as default.

- Full CPU feature-branch workflow [#51750638044](https://github.com/pirateal/MatrixFlow/actions/runs/51750638044): Python reference 11/11, RTL/synthesis 55/55. Includes independent external memory backend functional tests and full CPU/ALU/register-file/bus regression.
- External memory reset-abort workflow [#51751101372](https://github.com/pirateal/MatrixFlow/actions/runs/51751101372): four configurations passed (RF_LAYOUT 0/2 × CPU wait 0/2, backend wait 4). The test asserts reset while an external STORE is valid but not ready, confirms no write commits, then verifies only the restarted retry is accepted.
- Yosys backend synthesis workflow [#51751389690](https://github.com/pirateal/MatrixFlow/actions/runs/51751389690): internal mode and external valid/ready mode both passed `synth`, `check -assert` and `stat` (7/7 workflow steps).
- Full-CPU mapping data with the new top-level backend ports is in [FULL_CPU_MAPPING.md](FULL_CPU_MAPPING.md); these are still pre-layout Nangate45 mapping estimates.

The external interface is a functional RTL contract, not a finished physical memory subsystem. A real SRAM/BRAM macro, target-specific timing and read-latency adaptation, and FPGA validation remain open.
## Latest complete CPU v1 validation — 2026-12-25

The integrated CPU, reset-abort and expanded reset/handshake suite passed [GitHub Actions run #51749066293](https://github.com/pirateal/MatrixFlow/actions/runs/51749066293) on source commit `22c218cafd1c897b46bfdc8b95d0eb20a12f5b84`.

- CPU-reference job: passed.
- RTL/synthesis job: all 54 steps passed.
- Python-to-RTL retirement-state differential: 21 configurations passed.
- Reset-abort test: STORE and CALL stack-push reset-edge cases passed at configured waits 0, 1 and 3.
- Reset during stalled FETCH, fused PREFETCH, CALL and RET passed at wait=3; stalled STORE and post-fault reset recovery passed.
- Ready/valid request stability and exactly-once STORE/CALL side effects passed for RF_LAYOUT=0 and RF_LAYOUT=2.
- Nested CALL/RET and stack underflow/overflow tests passed.
- Full CPU eight-configuration Nangate45 mapping: all area/timing measurements matched exact repeats; see [FULL_CPU_MAPPING.md](FULL_CPU_MAPPING.md) and the uploaded `full-cpu-mapping-report` artifact.

The reset fix gates the shared-memory write commit with `!reset`. This prevents a data write from committing on the same clock edge that resets controller/execution-unit state. Unified memory contents remain preserved by reset.
## Current verification status — 2026-12-25

- Latest full Von Neumann CPU/RTL workflow observed before this documentation refresh: [run #438](https://github.com/pirateal/MatrixFlow/actions/runs/51714348864), successful. Both `cpu-reference` and `rtl-simulation` jobs completed successfully on commit `08155ffead8f6f5d791598ef374bf515f82a8238`.
- The branch tip at the start of this refresh was `b698c4f2d2395833f24b5846f74631c38a84b108`; [Research Factory run #31](https://github.com/pirateal/MatrixFlow/actions/runs/51721861567) passed on that tip. That factory run is useful regression evidence but is not a substitute for the complete Von Neumann CPU/RTL workflow.
- The current documentation and release-checklist changes are being made on `mf-von-neumann-architecture`. The full Von Neumann workflow is being configured to run on changes under `von_neumann/**/*.md`, so the new exact branch head will receive its own CPU/RTL validation.
- Until that exact-head run passes, retain the previous full run as the latest verified RTL result and do not claim release sign-off.

Date: 2026-12-24  
Branch: `mf-von-neumann-architecture`  
Latest complete verification run: https://github.com/pirateal/MatrixFlow/actions/runs/51549182015

## Functional verification

Both CI jobs passed:

- Python golden-model compile and unit-test suite.
- Icarus Verilog exhaustive 8-bit ALU testbench.
- Four 8-bit adder topologies compared with an independent 9-bit arithmetic reference over all 131,072 input vectors.
- 16-bit four-block group-prefix adder checked against a 17-bit arithmetic reference over 100,000 deterministic pseudo-random vectors.
- 32-bit and 64-bit multidimensional group-prefix adders each checked against independent extended-width arithmetic references over 100,000 deterministic vectors per width.

## Flattened generic synthesis

Yosys 0.52, with the same `hierarchy; proc; flatten; opt; stat` flow:

| Top module | Generic internal cells |
|---|---:|
| `matrixflow_ripple_adder8` | 48 |
| `matrixflow_block_cla_adder8` | 60 |
| `matrixflow_prefix_adder8` (expanded flat lookahead) | 103 |
| `matrixflow_hierarchical_prefix_adder8` (hierarchical group P/G) | 40 |
| `matrixflow_group_prefix_adder16` | 138 |
| `matrixflow_prefix_adder32` (Kogge–Stone-style prefix across 4-bit groups) | 291 |
| `matrixflow_prefix_adder64` (Kogge–Stone-style prefix across 4-bit groups) | 632 |
| `matrixflow_alu8` | 76 |

The 8-bit hierarchical group-prefix network has the smallest reported generic-cell total among the four 8-bit adder variants in this flow. That is a promising structural observation. It is not proof of lower physical area, delay, or power.

These are Yosys generic internal-cell statistics, not physical gate counts, FPGA LUT counts, ASIC area, delay, or power. No target library/device, timing constraints, placement, routing, or activity-based power analysis was used.

## MatrixFlow interpretation

The architecture now has two explicit computational levels:

1. Four-bit local arithmetic cells compute bit sums and expose boundary summaries (P) (group propagate) and (G) (group generate).
2. A higher-level group network combines those summaries using the associative operator:

`(P_hi,G_hi) o (P_lo,G_lo) = (P_hi P_lo, G_hi + P_hi G_lo)`

The 16-bit design composes four 4-bit cells. This is a concrete example of local detail plus a higher-dimensional interaction layer: the boundary state is sufficient to resolve carry dependencies, while the original operands remain available for the sum outputs.

## Next engineering step

The next experiment is a topology-controlled comparison at 32 and 64 bits:
- current Kogge–Stone-style prefix across 4-bit groups,
- Brent–Kung prefix across the same 4-bit groups,
- serial group carry using the same local CLA cells.

Use identical vectors and synthesis settings. Record generic cell count, prefix-combine node count, theoretical logic depth, and wiring/fan-out characteristics. Then synthesize against a named FPGA target and obtain actual LUT/register use and timing. Only after that should we compare event-driven/asynchronous variants. The present RTL remains ordinary combinational Boolean logic and does not establish clockless operation or negligible power.
