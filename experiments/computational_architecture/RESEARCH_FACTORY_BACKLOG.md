# MatrixFlow Research Factory — engineering backlog

This is the factory's execution queue. Items are ordered by dependency and value. The aim is to let independent CPU experiments run in parallel, retain exactness gates, and use measured evidence to choose the next work. A green workflow is not a performance claim.

## Operating rules

1. Every candidate starts with a reference implementation and an exactness test.
2. Every benchmark emits machine-readable JSON with source revision, shape, parameters, repeats, timings, and checksum/exactness status.
3. Compare like with like. Report setup, background construction, calibration, and controller overhead separately and include them in end-to-end totals where appropriate.
4. Sweep dimensions and workload patterns; do not generalise from one symmetric shape or one dirty-tile count.
5. Run independent candidates in parallel with fail-fast disabled. Keep each result artifact even if another candidate fails.
6. Do not alter production defaults automatically. A candidate needs exactness, repeated gains, and no unacceptable regression.
7. Hosted runners shortlist candidates. Hardware claims require a repeat on the target i5-10400 and, separately, the RTX 3060/CUDA path.

## Backlog

| ID | Priority | Work item | Current state | Completion evidence |
|---|---|---|---|---|
| F-001 | P0 | Core algebra, lattice, packed-kernel and end-to-end exactness | Automated | Core correctness lane green |
| F-002 | P0 | GCC/Linux and MSVC/Windows portability | Automated | Both platform lanes green |
| F-003 | P0 | FP4 residue/precompute sweep over tile sizes | Automated | All six size artifacts and exactness |
| F-004 | P0 | Queue-vs-scan density sweep | Automated | Nine density points, exact checksums |
| F-005 | P0 | Adaptive queue-vs-scan selector threshold sweep | First sweep completed; exact, policy still experimental | Run 51718303918: 25 density/cutoff combinations, both engines and selected output match full reference |
| F-006 | P1 | Quantify controller regret against the faster measured engine; select a conservative threshold with a deadband | Frontier-aware first pass complete; repeatability pending | Pass39: 15/15 exact, policy agrees with isolated winner in 12/15, maximum positive recorded regret about 1.13%; repeat across runs and shapes |
| F-007 | P1 | Add spatial distributions (clustered, evenly spaced, random) to queue/scan comparison | First campaign complete: 15/15 exact | Run 51718303918; clustered queues win at all tested densities, while even/random cross toward scan near 96–128 |
| F-008 | P1 | Compare full recompute, scan-delta, queue-delta, and adaptive policy with background/setup accounting | First batch campaign complete: 6/6 exact | Pass38: one-query reuse is slower; four-query reuse is 2.29–3.75x faster than repeated full recomputation with setup included |
| F-009 | P1 | Explore unequal outer lattice dimensions and local tile shapes; include linear/nonlinear interaction variants | First structured GF(16) family complete | Run 51718303918; eight linear/nonlinear variants exact over unequal 2D–5D outer lattices; arbitrary dense weights remain unproven |
| F-010 | P1 | Explore 2D→3D→4D→higher-dimensional tensor layouts and alternative traversal schedules | Extended with 2D–5D GF(16) sweep | 8D/12D/16D/20D structured tensor orders, non-symmetric input/output shapes, exact oracle, and timing records |
| F-011 | P1 | Extend FP4/FP8 and GF(16) packed arithmetic comparisons | Partial | Scalar oracle, packed implementation, randomized and directed tests |
| F-012 | P1 | CPU MoE/NPU integration and bounded model/fabric workloads | Automated smoke path | CPU tests and benchmark artifacts; no GPU claims |
| F-013 | P2 | RTL arbiter/ALU synthesis matrix and architectural completion equivalence | Separate project lane | Yosys/available synthesis reports, area/delay, reference equivalence |
| F-014 | P2 | Cache, alignment, vectorization, compiler and thread-count sweeps | Partial | GCC/MSVC records, cache-size working sets, stable repeated gains |
| F-015 | P2 | CUDA kernels and GPU-vs-CPU comparison | Blocked on GPU runner | Self-hosted NVIDIA runner, correctness first, device metadata |
| F-016 | P2 | Generate a consolidated report with pass/fail, candidate rankings, missing artifacts and next experiments | Automated baseline | Aggregate report covers every lane and indexes all JSONL artifacts |
| F-017 | P1 | Select queue or scan using measured geometric frontier plus dirty count | First campaign complete: 15/15 exact; repeatability pending | Pass39: 12/15 selections match isolated faster engine; positive recorded regret max about 1.13%; policy cost 0.002–0.039 ms |
| F-018 | P1 | Measure background reuse across repeated input changes | First campaign complete: 6/6 exact | Pass38: four-query batches 2.29–3.75x faster; one-query paths slower; expand query counts and validate real persistent-background semantics |
| F-019 | P1 | Sweep structured basis rank and add INT4 residual correction | Complete within generated structured-plus-sparse GF(16) family: 48/48 exact | Run 51720034362: 2D–5D, ranks 1/2/4/8, residual 0/1/5%; 2D apply may regress, 3D–5D all cases faster; materialisation excluded from apply |
| F-020 | P1 | Test low-rank plus sparse INT4 residual on imported public model weights | Pass41 first numerical results show ranks ≤64 are not accurate enough; corrected batch is queued | One pinned middle layer, three BF16 MLP weights, ranks 8/16/32/64, residual 0/1/5%, bounded output error and coordinate-inclusive storage |
| F-021 | P1 | Reproduce shortlist benchmarks on target desktop and compare compiler/CPU paths | Planned | Windows i5-10400 test instructions/results, working-set/cache report; then CUDA path separately on RTX 3060 |

## Current factory wave

The queue/scan controller is a configurable research policy, not a production default. The new matrix sweeps dirty counts 48, 64, 80, 96 and 128 against queue cutoffs 48, 64, 80, 96 and 112. Each run computes scan, queue and selected outputs, checks all against the full reference, and records the selected engine and regret relative to the faster of the two measured engines.

The initial policy uses a fixed threshold solely to make the threshold sweep measurable. It is not assumed to be optimal. The follow-up is to test a conservative deadband or cost model and include any calibration overhead in the total.

The first expanded wave (run 51718303918) completed 69/69 jobs. All 15 queue/scan spatial cases and all eight unequal-dimensional variants passed exactness. Clustered inputs strongly favour queue propagation at the tested densities; even/random inputs approach parity and favour scan slightly at higher densities. This invalidates a universal changed-count threshold. The next iteration adds initial-neighbour-frontier size and its measurement cost as a possible geometric selector feature. The unequal-dimensional cases show large exact operation/storage ratios for the generated structured GF(16) tensor; they do not imply arbitrary dense tensor compression. The one-shot background-plus-delta accounting was slower than full recomputation in all 15 spatial cases, so sparse reuse only has a plausible advantage when the background trajectory persists across multiple updates.

## Definition of done for a research item

- The implementation compiles on the intended runner.
- Directed and deterministic randomized exactness checks pass.
- Benchmark output is retained as an artifact.
- The report records shape, compiler, runner, parameters, repeats and timing boundaries.
- Results are compared across more than one relevant workload point.
- The item is marked complete only when its completion evidence exists; otherwise it stays pending.

## Next-wave selection

After the first spatial/dimensional expansion, the factory should prioritise frontier-aware queue/scan selection, repeated-update amortisation of shared backgrounds, higher-rank/multi-core nonlinear interactions, then FP4/FP8 packed arithmetic. RTL synthesis remains a separate toolchain lane; CUDA remains blocked on a self-hosted NVIDIA runner.


## Current policy and next batch

The first Pass39 policy is deliberately simple: use queue for at most 32 changed tiles, or when the unique one-hop frontier occupies no more than 4.5 tiles per source; otherwise use scan. The factor 4.5 is a hypothesis informed by the current 12^4 spatial sample, not a calibrated universal threshold. The policy lane reruns all 15 pattern-density points and records exactness and decision overhead. F-017 stays open until repeat runs and additional lattice sizes confirm low regret.

Pass38 varies 1 versus 4 queries against 8, 32 and 96 changed tiles per query. This isolates the key amortisation question: whether a shared baseline trajectory pays off only when multiple inputs reuse it. It includes setup costs and verifies every output against a full recomputation oracle.

After these two lanes, the factory moves to rank sweeps and residual correction for structured GF(16) tensors, then imported-weight decomposition. Production defaults stay unchanged until the evidence is repeated on the i5-10400 target and the GPU path can be separately validated.


## Pass38/Pass39 completion and Pass40 execution

Run 51719366891 completed 90/90 jobs. The frontier-aware selector is exact across all 15 spatial cases and has low first-pass regret, but it is not a production choice until independently repeated. Background reuse is only beneficial in the tested multi-query case: four queries sharing one background beat repeated full recomputation by 2.29–3.75x; a single query did not amortise the setup.

Pass40 adds 48 cases over four unequal-dimensional families, four ranks and three sparse residual densities. It charges residual values and row/column coordinates in the storage model, verifies exact reconstruction and checks apply output equality. All claims remain limited to generated structured-plus-sparse GF(16) weights. Imported model weights and arbitrary dense weights are still open work.


## Pass40 outcome and next work

Run 51720034362 completed successfully with all 48 rank/residual jobs and the aggregate report. Exact reconstruction and exact output match passed for every generated case. Across the tested 2D/3D/4D/5D families, storage ratios ranged from 1.70x to 921.6x; apply speed ranged from 0.61x to 424.69x. The 2D residual cases show that scatter overhead can defeat runtime gains even when storage is reduced. Every 3D–5D case in this matrix measured faster apply than dense execution. Factor creation was excluded from apply timing and must be amortised in a real use case.

The next critical validation is F-020: import real public model tensors and measure whether the structure exists in actual weights. Do not assume the generated low-rank family generalises. Record per-layer rank/error curves, residual sparsity, coordinate overhead, actual storage, factor build time, and inference-time apply. Include a dense fallback whenever the representation fails a stated error bound. Then complete F-021 on the user's i5-10400/Windows target; hosted runner timings are not desktop performance claims.


## Pass41 real-model weight lane

The factory now has a one-time sampling job for HuggingFaceTB/SmolLM2-135M and a 36-case follow-on matrix. The source revision and weight-file SHA-256 are captured in the artifact manifest. The measured method uses FP16 low-rank factors plus signed INT4 residual values and a scale, with coordinate bits charged to storage. It is intentionally distinguished from GF(16) arithmetic and from exact lossless compression. This first sample covers only layer 15's gate/up/down MLP projections; expanding across all layers and measuring end-to-end inference remains future work.


| F-022 | P1 | Build fail-closed production batch acceptance and candidate selection | Workflow stage added; first result pending | All 36 real-model cases complete; each MLP projection must meet <=1% output error, >=1.0x storage and >=1.0x apply; otherwise dense fallback |

## Production batching policy

Pass41 now culminates in `hf-production-batch`, which gathers the full real-model matrix and emits a candidate manifest only if all three MLP projections have a qualifying rank/residual configuration and the full 36-case matrix completed. The initial limits are output relative error <=1%, storage ratio >=1.0x and measured apply speedup >=1.0x. An incomplete or failed sweep results in `dense-fallback`. No automatic deployment or production-weight replacement occurs. The next deliverable after a candidate is selected is a native runtime implementation and full-model inference validation.


## Pass42 — real-weight two-axis 4D Tucker cross-lattice

| F-024 | P2 | Compare two-sided Tucker/HOSVD outer bases plus a local 4D interaction core against imported model weights | Prototype and unit tests available; separate 36-case reference lane | Exact reference, FP16 A/B/core factors, signed INT4 residuals with four-coordinate costs, output error, storage, MACs, factor-build time and measured apply timing |

Pass41 outcome: all 36 SmolLM2-135M layer-15 gate/up/down cases completed. Output relative errors were approximately 0.66–0.98, even where storage ratios reached roughly 4.3x–52.4x. No case met the 1% output-error requirement. Some large speed ratios belonged to the least accurate configurations and are not usable model acceleration. Dense fallback is the correct outcome.

The first Pass41 production-gate attempt also exposed an artifact-collection issue: `merge-multiple: true` flattened 36 identically named JSONL results, leaving only one observed case. The workflow now keeps each artifact in its own directory, and the gate checks unique case keys as well as exact case count. The report directory is created before tee opens its output file.

Pass42 tests a two-sided outer Tucker factorization:
`T[o_cell,i_cell,o_local,i_local] ~= A[o_cell,r_out] * G[r_out,r_in,o_local,i_local] * B[i_cell,r_in]`.
This is an approximation of arbitrary imported tensors, not a lossless identity. The same strict gate applies: all 36 unique configurations, <=1% output relative error, >=1.0x coordinate-inclusive storage ratio, and >=1.0x measured apply speedup for every projection. Otherwise retain dense fallback.


| F-023 | P1 | Validate Pass43 shared-local-basis cross-lattice projection on imported model weights | Pass43 implementation and four local unit tests complete; 54-case GitHub batch queued | Compare shared local bases + per-cell interaction cores + INT4 residual against global low-rank; retain dense fallback unless every MLP projection passes accuracy, storage and speed gates |

Pass43 expands the imported-weight research from a single global low-rank approximation to the shared-local-basis cross-lattice method. Pass42's 4D Tucker lane remains independent. The factory now runs both matrices in parallel and combines their 90 records into one fail-closed production batch gate. A passing metadata gate is only a shortlist: packed payload serialization, native CPU execution, full-layer inference, and target-PC measurements remain separate required milestones.


| F-024 | P1 | Capture actual SmolLM2 layer-15 MLP inputs for approximation validation | Pass44 CPU hook capture and activation-aware projection evaluation implemented; CI pending | Use pinned checkpoint revision and real token activations for gate/up/down projections; fail closed on Gaussian-only candidates |


## Pass45 — high-rank cross-lattice refinement on real activations

| F-025 | P1 | Test whether higher shared-local ranks and 10% residuals recover activation accuracy without losing compactness or apply speed | 36-case matrix committed; CI pending | Three real projections × two block sizes (64/96) × ranks 24/32/48 × residual densities 5/10%; exact activation archive, FP16 factor round-trip, full coordinate cost, fail-closed 1% output error + storage/speed gate |

Pass44 validated the earlier 90 cases against actual SmolLM2 layer-15 forward activations (303 captured rows per projection). No configuration met all acceptance constraints. The highest global low-rank example still had approximately 45.9% output-relative error on gate_proj; Pass43 rank-16 shared-basis examples remained around 76–95% on the sampled high-rank cases. Some factor paths were faster, while others were slower than dense execution.

Pass45 expands local rank to 24/32/48 and residual density to 5/10%, across block sizes 64/96 and all three MLP projections. It reuses the same activation-pinned cross-lattice implementation and FP16 factor path; only the experiment tag and parameter sweep differ. The combined gate now requires exactly 126 unique records (36 Pass41 + 54 Pass43 + 36 Pass45), consistent model/activation hashes, successful sampler/capture/matrix jobs, and the same <=1% output error, >=1x storage, >=1x apply speed thresholds. A higher residual budget is an experimental variable, not permission to relax the error gate.


| F-026 | P1 | Test activation-conditioned input subspaces on disjoint real SmolLM2 prompt splits | Pass46 code and 18-case factory lane added; CI pending | Build basis only from training prompts; evaluate holdout token outputs, FP16 factor storage, actual apply timing, pinned archive integrity, and 1%/1x/1x gate |


| F-027 | P1 | Test activation-weighted output SVD on disjoint SmolLM2 prompt holdout | Pass47 implementation, tests and 18-case factory lane added; CI pending | Truncated SVD of training projection outputs, least-squares input lift, FP16 factors, holdout error, storage and actual apply timing |


| F-028 | P1 | Validate output-tiled activation-weighted projection on real SmolLM2 activations | Pass48 implementation and 18-case batch committed; CI pending | Independent per-output-tile SVD and input lifts, FP16 factors, padded storage/operation costs, disjoint holdout, strict 1%/1x/1x gates |


| F-029 | P1 | Re-test activation-weighted projection with a larger balanced SmolLM2 prompt corpus | Pass49 40-prompt capture and 18-case weighted-SVD batch implemented; CI pending | Eight topic groups × five prompts; four train and one interleaved holdout per group; ranks 64/96/128/192/256/320; separate activation hash and exact 32/8 split gate |
