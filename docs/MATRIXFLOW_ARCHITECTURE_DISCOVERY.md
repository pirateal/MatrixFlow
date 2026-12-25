# MatrixFlow Architecture Discovery — experiment protocol and current findings

**Branch:** `mf-computational-architecture`  
**Evidence snapshot:** Research Factory run [#51](https://github.com/pirateal/MatrixFlow/actions/runs/51732926587), commit `e21737ea710a3082c93bc9961a78bd4d85dce843` (26/26 reported job families successful; 100/100 matrix jobs successful).

## Why this programme exists

The current workflow already explores many layouts and operators, but a green experiment matrix is not proof that a candidate is a better processor. This programme separates algebraic correctness, useful application speed, preprocessing cost, storage, memory traffic, and deployability. It also keeps the conventional CPU release track independent from speculative MatrixFlow fabric work.

## Findings from the 372-record Run #51 report

The report shows useful candidate signals, but also demonstrates why apply-only speedup must not be promoted as end-to-end acceleration.

| Candidate family | Run #51 apply-speedup median | Observed range | Interpretation |
|---|---:|---:|---|
| Activation-conditioned input subspace (Pass46) | 6.70x | 2.90–23.68x | Strongest repeatable apply-only signal in this sample; factor build is about 15–47 ms in representative rows and must be amortized/cached. |
| Activation-weighted output SVD (Pass47) | 4.57x | 2.37–14.89x | Promising apply path; build cost about 37–74 ms in representative rows. |
| Balanced activation-weighted output SVD (Pass49) | 3.14x | 1.31–7.71x | Promising but variable; build cost about 204–399 ms in representative rows. |
| Output-block weighted SVD (Pass48) | 1.75x | 0.89–4.41x | Mixed; some configurations lose to dense apply. |
| FP16 factor + INT4 residual (Pass41) | 0.67x | 0.12–31.85x | Highly variable; not a general promotion candidate. |
| 4D Tucker + INT4 residual (Pass42) | 0.51x | 0.13–2.60x | Usually slower at apply in this sample; needs shape/rank-specific evidence. |
| Cross-lattice shared/local bases + INT4 residual (Pass43) | 0.62x | 0.13–11.63x | Very variable; often slower than dense apply. |
| Cross-lattice rank refinement (Pass45) | 0.12x | 0.07–0.24x | Reject as a general fast path for this workload/sample. |

Medians/ranges above are calculated from the 372 benchmark records in the Run #51 Markdown artifact, grouped by experiment name. They describe the recorded CPU run and are not cross-machine performance claims.

### Important negative/qualification results

- Pass38 end-to-end queue/scan accounting shows the queue path at roughly parity with full recompute once the background index build is included in the recorded example (about 294 ms versus 288 ms). Incremental-only timings must not be presented as total speedup.
- Pass36/39 show queue/spatial deltas sometimes faster than scan deltas, but end-to-end estimates often remain dominated by background build/recompute. Keep the full, incremental, index-build and policy-decision times separate.
- The cross-lattice and residual methods have several fast individual samples, but their distributions include substantial slowdowns. A single best sample is not a promotion gate.
- Pass46's apply-only gains are the best next candidate to investigate, not a validated model-level speedup. Measure factor-build amortization, batch size, cache lifetime, memory footprint, quality/error and full token-step latency.

## Required measurement contract for every candidate

1. **Correctness:** deterministic seed; exact equality where intended; otherwise max/mean error, relative error, output quality and an explicit tolerance.
2. **Baseline:** same input, dtype, shape, hardware, thread count and warm/cold state; compare against dense NumPy/C++ or the simplest correct CPU implementation.
3. **Timing:** separately record setup/factorization, residual extraction, packing, transfer, apply, reconstruction and end-to-end time. Report median and spread over repeated runs.
4. **Memory:** model bytes, packed bytes, residual bytes, temporary peak, index/basis storage and cache-resident working set.
5. **Traffic:** count bytes read/written at each level where instrumentable; otherwise label analytical estimates, not measurements.
6. **Scaling:** sweep dimensions, rank, sparsity, batch size, reuse count and cache capacity. Include awkward/irregular dimensions.
7. **Promotion:** require repeatability on a second runner/configuration and a workload-level win after all setup and reconstruction costs. Keep regressions and negative results in the report.

## Architecture discovery tracks

- **A. Computational primitives:** derive and exhaustively validate FP4/Z16/GF(2)/GF(16) operators; test fused select+route+arithmetic and local feedback against truth-table/software baselines.
- **B. Geometry and topology:** 2D–6D, rectangular/unequal cells, irregular tilings, overlapping cubes, Morton/linear order, local and global connectivity. Measure address-generation and routing overhead.
- **C. Feedback/dataflow:** synchronous and event-driven versions of the same recurrence; verify state equivalence, back-pressure, termination and deterministic replay.
- **D. Memory-resident execution:** compare materialize-then-compute, fused local update, queue/scan and sparse/dense adaptive policies with complete traffic accounting.
- **E. Neural projection:** prioritize Pass46/47 as hypotheses; compare dense, low-rank, Tucker, cross-lattice and activation-conditioned bases on the same real HF weights and held-out activations.
- **F. Hardware realization:** synthesize only candidates that pass software gates; report generic cell count separately from mapped area, timing, FPGA fit and physical memory assumptions.

## Immediate next actions

1. Extend Pass46/47 evaluation to repeated-token and changing-activation workloads. Compute break-even reuse count from measured setup + apply costs; include basis cache bytes and eviction.
2. Add a paired benchmark report that emits per-case baseline/candidate correctness, setup, apply, end-to-end, bytes and quality in one row.
3. Re-run queue/scan/dirty-tile policies with index-build amortized over realistic batches and include full-recompute as the always-available baseline.
4. Promote no factorized/cross-lattice method until full workload wins persist across shapes and at least two independent runner configurations.
5. Keep CPU v1 acceptance in `von_neumann/CPU_V1_RELEASE_CHECKLIST.md`; do not hold CPU sign-off hostage to speculative NPU research.

## Current CI entry points

- [Computational architecture run #381](https://github.com/pirateal/MatrixFlow/actions/runs/51732926395) — CPU reference and Windows MSVC passed.
- [Research Factory run #51](https://github.com/pirateal/MatrixFlow/actions/runs/51732926587) — 100/100 jobs passed; report artifact contains 372 benchmark records.
- [Open multidimensional RTL tile PR #25](https://github.com/pirateal/MatrixFlow/pull/25) — useful CPU/RTL prototype, still draft; inspect symbolic control and numerical FP4 paths separately before any integration.

## Acceptance status

- [x] Current experiment matrix completed without job failures.
- [x] Research report collected as a GitHub Actions artifact.
- [x] Negative and mixed performance results identified; no unsupported global speedup claim.
- [ ] Pass46/47 full amortized end-to-end evaluation completed.
- [ ] Common paired benchmark schema and memory-traffic accounting applied to all candidate families.
- [ ] Best candidate reproduced on a second independent runner/configuration.
- [ ] Hardware mapping and target memory assumptions independently reviewed.
