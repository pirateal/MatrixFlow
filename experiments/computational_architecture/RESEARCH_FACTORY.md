# MatrixFlow Research Factory

The Research Factory is the parallel campaign entry point for CPU-first MatrixFlow development.

Workflow: [MatrixFlow Research Factory](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-research-factory.yml)  
Workflow file: `.github/workflows/matrixflow-research-factory.yml`

## Why this exists

The earlier pass-by-pass approach serialised experiments and spent much of the development cycle waiting for one benchmark before starting another. The factory fans independent work out across GitHub-hosted runners and reunites the evidence as one artifact.

It is deliberately a research harness, not a replacement for correctness gates or a mechanism that automatically promotes experimental kernels into production.

## Campaign lanes

| Lane | Execution | Purpose |
|---|---|---|
| Core correctness | Ubuntu CPU | Existing computational-architecture unit suite and representative algebra, weighted 4D, packed end-to-end and matrix-multiplier checks |
| FP4 size sweep | Six parallel Ubuntu jobs | Pass64 calculated-residue vs precomputed-residue benchmark at 8, 12, 16, 20, 22 and 24 tiles per axis |
| Queue-delta density sweep | Nine parallel Ubuntu jobs | Compare exact queue, scan-delta and full recomputation at 1, 8, 32, 48, 64, 80, 96, 128 and 512 changed tiles on a 12^4 tile lattice |
| Queue/scan controller sweep | 25 parallel Ubuntu jobs | Five dirty densities × five queue cutoffs; verifies queue, scan and selected policy against full reference and records policy regret |
| Queue/scan spatial-pattern sweep | 15 parallel Ubuntu jobs | Clustered, farthest-point even, and deterministic random source layouts × five matched densities; includes queue index setup and background build accounting |
| Unequal-dimensional GF(16) sweep | Four parallel Ubuntu jobs | 2D–5D outer lattice axes with independent unequal input/output and local shapes; dense vs factorized FP4/GF(16) execution, linear and nonlinear cross-axis variants |
| Adaptive controller | Ubuntu CPU | Sparse/dense, hysteresis, cost-aware and spatial-controller exactness suites |
| Windows portability | Windows/MSVC | Independent compile, smoke exactness and representative benchmark |
| MoE/NPU CPU | Ubuntu CPU, checked out from `mf-npu/olmoe-expert-v1` | FP4 reversible/GF16 lattice, adaptive/interaction/multiscale/unified-fabric tests and CPU expert smoke path |
| Aggregate | Ubuntu | Collects lane artifacts and writes a campaign report |

The six FP4 jobs, nine queue-delta density jobs, 25 queue/scan policy jobs, 15 spatial-pattern jobs and four unequal-dimensional jobs run independently with `fail-fast: false`, so one failed point does not erase useful results from the others. The workflow retains individual artifacts for 30 days and the aggregate report for 90 days.

## Launch

On GitHub, open **Actions → MatrixFlow Research Factory → Run workflow** on branch `mf-computational-architecture`.

Choose 7, 15 or 25 repeats. Keep the MoE/NPU CPU lane enabled for a whole-project campaign. A push to computational-architecture source files also launches the default campaign.

## Interpretation and guardrails

- Each lane reports its own pass/fail status. A green benchmark does not prove a performance improvement; compare medians and checksums.
- Exactness checks run before timed benchmark measurements.
- Hosted-runner CPU models and load vary. Use these results to shortlist candidates, then repeat on the target i5-10400 and RTX 3060 machine before claiming hardware-specific gains.
- The Windows runner is a separate compiler/platform check, not a directly controlled timing comparison with Ubuntu.
- CUDA is not assumed to be available on hosted runners. The NPU lane intentionally validates the CPU reference path.
- No result is automatically merged into the production kernel. Promote only a change that is exact, repeatable, and improves the target workload without unacceptable regressions.

## Factory expansion plan

The next factory wave is designed to increase independent experiments without making correctness dependent on benchmark success:

1. **Layout and schedule matrix:** run Morton ordering, compact connection schedules, topology/operator separation, and sparse-delta alternatives as separate jobs. Each candidate must pass its existing exactness test before timing.
2. **RTL synthesis:** add a Yosys lane for the arbiter/ALU RTL experiments, recording cell counts and timing estimates as synthesis proxies. Keep these separate from software CPU timings.
3. **Compiler/platform matrix:** retain GCC/Linux and MSVC/Windows as separate portability lanes; never compare their raw times as if they were the same machine.
4. **NPU CPU validation:** retain the independent MoE branch test path and extend it with bounded shape sweeps only after the smoke tests remain stable.
5. **CUDA:** use a self-hosted GPU runner for NVIDIA measurements. Hosted CPU runners cannot establish CUDA performance.

Each new lane must upload machine-readable records, include source revision and CPU/compiler metadata, and keep correctness checks separate from performance ranking. The aggregate identifies failed or skipped lanes and reports available timing and ratio fields instead of assuming one fixed timing-field name.

## Development rule

The factory is a research accelerator, not an automatic kernel promoter. A candidate advances only when its exactness checks pass, repeated runs show a stable improvement, and the target workload benefits. Hosted-runner winners are shortlisted for confirmation on the i5-10400/RTX 3060 system.

## First expanded campaign findings — run 51714370026

All 16 jobs passed, including the five layout/schedule candidates, six FP4 size points, core exactness, adaptive controller, Windows/MSVC, and CPU MoE/NPU validation.

The candidate records are useful architectural evidence, but not yet production decisions:

| Candidate | Exactness | Observed result | Interpretation |
|---|---:|---:|---|
| Morton tile ordering | Pass | 3.875 ms vs 3.610 ms row-major (0.932x) | Reject as a default at this tested size; Morton was slower |
| Compact 4D schedule | Pass | 3.745 ms vs 4.408 ms row-major (1.177x) | Promising; schedule build cost was 0.346 ms |
| Topology/operator separation | Pass | 4.511 ms vs 4.469 ms interleaved (0.991x) | Essentially neutral/slightly slower |
| Event-driven sparse update | Pass | 23.476 ms vs 310.663 ms full recomputation (13.23x) | Strong sparse-workload result; background trajectory is precomputed |
| Queue delta propagation | Pass | 28.117 ms vs 30.247 ms scan-delta; 15.20x vs full recomputation | Queue adds about 7.6% over scan-delta at 32 changed tiles |

These are hosted-runner observations at one principal workload point, not target-PC results. The sparse speedups compare against full recomputation while reusing a precomputed background trajectory; they must not be interpreted as free computation or a speedup over the entire baseline workload including background construction.

Run 51714370026 exposed a report-format bug: the aggregator expected `kernel_ms`, while candidates emit different timing keys. The workflow now enumerates numeric `*_ms` fields and ratio fields, and adds a five-point changed-input-density sweep for the queue implementation. That sweep will establish where queue bookkeeping wins, where scan-delta is competitive, and where sparse propagation should yield to full recomputation.

## Queue-delta density findings — run 51716559903

All 20 jobs passed, including the five original queue-density points and all other factory lanes. The density measurements (12^4 tiles, four iterations, seven repeats, exact output) were:

| Changed tiles | Scan delta (ms) | Queue delta (ms) | Scan / queue |
|---:|---:|---:|---:|
| 1 | 2.333 | 1.070 | 2.18x |
| 8 | 8.064 | 6.362 | 1.27x |
| 32 | 23.382 | 21.880 | 1.07x |
| 128 | 102.492 | 103.942 | 0.986x |
| 512 | 126.826 | 131.937 | 0.961x |

Queue propagation wins at 1, 8 and 32 changed tiles. Scan-based delta is slightly faster at 128 and 512. The crossover is therefore between 32 and 128 changed tiles for this workload. The queue's advantage falls as the event frontier grows; its bookkeeping is not universally beneficial.

Important measurement boundary: both delta timings receive a precomputed background trajectory. They are comparable to each other, but their ratios against `full_ms` do not represent an end-to-end speedup because background construction is outside the timed delta paths. Do not quote `full_over_queue` as a full-workload speedup without adding the background build cost.

Run 51717140962 refined the crossover with 48, 64, 80 and 96 changed tiles. The nine-point campaign completed all 25 jobs successfully, including Linux, Windows/MSVC, FP4, adaptive-controller and MoE/NPU CPU validation. Every queue-density point reported exact output equality.


## Refined queue-delta crossover — run 51717140962

All 25 jobs passed. The queue-density lane used a 12^4 tile lattice, four iterations and seven repeats per point. The measured results were:

| Changed tiles | Scan delta (ms) | Queue delta (ms) | Scan / queue |
|---:|---:|---:|---:|
| 1 | 4.092 | 1.699 | 2.408x |
| 8 | 7.583 | 6.172 | 1.229x |
| 32 | 24.130 | 22.648 | 1.065x |
| 48 | 32.781 | 31.487 | 1.041x |
| 64 | 41.359 | 40.324 | 1.026x |
| 80 | 50.093 | 48.913 | 1.024x |
| 96 | 59.415 | 58.950 | 1.008x |
| 128 | 83.361 | 83.563 | 0.998x |
| 512 | 150.049 | 153.602 | 0.977x |

Queue remains faster through 96 changed tiles in this run, but its margin has nearly disappeared by 96. Scan is marginally faster at 128 and clearly ahead at 512. The practical crossover region is therefore between 96 and 128 changed tiles for this workload. The small differences at 64–128 are within the range where hosted-runner noise and repeat-to-repeat variation matter; they do not justify a hard production threshold by themselves.

**Controller design implication:** use queue propagation in the clearly sparse region; prefer scan in the clearly dense region; treat the intermediate band as uncertain and use a conservative policy or a cost estimate with hysteresis. A candidate controller must measure its own decision overhead, verify output equality against both paths, and repeat the transition points before promotion. The existing controller unit tests passing establishes correctness of those tested policies, not that a particular density threshold is optimal. Also, Pass33's robust cost controller currently selects between sparse delta propagation and dense full recomputation; it does not yet select between Pass24's queue and scan delta engines. A separate queue-versus-scan policy and benchmark are required before claiming that the measured crossover is implemented adaptively.

All scan and queue delta timings reuse a precomputed background trajectory. They are fair for comparing the two delta algorithms, but neither is an end-to-end speedup against full recomputation unless background construction and controller/setup costs are included. Hosted-runner timings are shortlist evidence only; confirm on the target i5-10400 before making hardware-specific claims.

Other candidate conclusions remain unchanged: Morton ordering was slower, topology/operator separation was effectively neutral, compact 4D scheduling remains promising, and the event-driven sparse update shows a large benefit only when the precomputed-background boundary is respected.


## Factory backlog and automated queue/scan controller

The prioritized engineering backlog is maintained in [RESEARCH_FACTORY_BACKLOG.md](RESEARCH_FACTORY_BACKLOG.md). It records each work item, priority, automation state and the evidence required before marking it complete.

Pass35 adds a configurable queue-versus-scan policy experiment in `fp4_queue_scan_controller_4d.cpp`. The workflow sweeps five dirty densities (48, 64, 80, 96, 128) against five queue cutoffs (48, 64, 80, 96, 112), for 25 independent jobs. Each run:
- computes queue and scan outputs and checks both against the full recomputation reference;
- runs the selected policy and checks it against the same reference;
- includes queue dependency-table construction in the timed queue path;
- reports selected engine, queue/scan/adaptive timings, and regret relative to the faster measured engine.

The cutoff is an experimental parameter, not a production setting. This first pass is a static policy sweep; it does not yet implement a dynamic calibration/hysteresis policy. The next backlog items are spatial-pattern testing, end-to-end background/setup accounting, and a robust selector that can justify its calibration overhead.


## Spatial queue/scan and unequal-dimensional expansion

The next automated wave adds two independent research lanes:

- **Pass36 — queue/scan spatial distribution.** For matched dirty counts, deterministic clustered, farthest-point evenly distributed, and seeded-random sources are tested on the same 12^4 toroidal tile lattice. Queue, scan-delta, and full perturbed recomputation must produce exactly the same final state. The queue timing includes dependency-index construction. Background trajectory generation is measured separately; the report carries both incremental timings and background-plus-delta end-to-end estimates.
- **Pass37 — unequal-dimensional FP4/GF(16) cross-lattice.** Four jobs cover 2D, 3D, 4D, and 5D outer-axis families (corresponding to 8D, 12D, 16D, and 20D tensor orders when output/input outer and local axes are written explicitly). Each case uses different input/output outer shapes and local shapes. A shared basis plus interaction core builds a structured tensor over GF(16); dense materialized execution is checked bit-for-bit against factorized contraction. The nonlinear variant applies a GF(16) S-box and a cross-axis gate coupling outer and local input neighbours before projection. This proves equivalence for the generated structured operator, not arbitrary dense tensors or universal compression.

These lanes expand the automated backlog without promoting experimental code into the production path. First-run timing and exactness evidence will determine the next batch.


## Pass35–Pass37 factory results — run 51718303918

The expanded campaign completed **69/69 jobs successfully**. All four lanes required for this analysis (queue/scan density, static controller matrix, spatial queue/scan, and unequal-dimensional GF(16)) emitted exact-match records. The aggregate artifact contains 69 benchmark records; no record reported `exact_match=false`.

### Pass35 — queue/scan threshold matrix

The 25 fixed-threshold combinations (48, 64, 80, 96 and 128 changed tiles × five queue cutoffs) all matched the full reference. At 96 changed tiles, queue and scan were essentially tied; at 128, scan's median advantage was still modest and runner variability was visible. A cutoff of 96 is a candidate only for the tested regularly generated input pattern. The selected-policy regret stayed small for most combinations, but the result does not establish a stable production policy.

### Pass36 — spatial distribution changes the answer

All 15 cases passed exact queue/scan/full-reference comparison on the 12^4 tile grid (four iterations, seven repeats). Representative incremental timings, with queue dependency-index construction included:

| Pattern | Changed tiles | Scan delta (ms) | Queue delta (ms) | Scan / queue |
|---|---:|---:|---:|---:|
| Clustered | 8 | 4.901 | 3.183 | 1.540x |
| Clustered | 64 | 9.888 | 8.502 | 1.163x |
| Clustered | 128 | 11.892 | 10.856 | 1.095x |
| Even | 8 | 10.474 | 8.340 | 1.256x |
| Even | 64 | 58.556 | 58.058 | 1.009x |
| Even | 128 | 77.859 | 78.769 | 0.988x |
| Random | 8 | 7.834 | 6.401 | 1.224x |
| Random | 64 | 40.924 | 40.852 | 1.002x |
| Random | 128 | 69.342 | 69.616 | 0.996x |

The full 15-row data set is retained in the run artifacts. Clustered changes preserve a much smaller overlapping frontier: queue is faster at every tested clustered density, including 128. Even/random patterns approach parity around 64 and favour scan slightly at 96–128. Therefore **dirty tile count alone is not enough** to choose an engine.

A second key finding is the end-to-end boundary. The background trajectory takes roughly 323–442 ms in these cases. Adding that cost to scan/queue update time makes the one-shot background-plus-delta path slower than full recomputation in all 15 samples. Sparse propagation can still be useful when that baseline trajectory is already cached and reused for multiple updates, but it is not a one-shot win in this experiment.

### Pass37 — unequal-dimensional exact GF(16) factorization

All eight variants (linear and nonlinear for each outer dimension) passed bit-for-bit equality between dense materialized execution and factorized contraction. Four outer dimensions were tested: 2D, 3D, 4D and 5D; the corresponding four-axis-group tensor orders are 8D, 12D, 16D and 20D. Input/output outer shapes and local shapes are deliberately unequal.

| Outer dimensions | Tensor order | Output × input elements | Rank | Dense/factor op & storage ratio | Linear apply speedup | Nonlinear end-to-end speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 8 | 36 × 48 | 2 | 10.29x | 1.56x | 1.18x |
| 3 | 12 | 144 × 144 | 3 | 24.0x | 7.84x | 3.97x |
| 4 | 16 | 384 × 576 | 3 | 76.8x | 30.22x | 18.67x |
| 5 | 20 | 1536 × 2304 | 3 | 307.2x | 142.31x | 103.47x |

The dense/factor ratios are exact operation/storage count ratios for the **constructed shared-basis-plus-core tensor**. They are not evidence that arbitrary dense tensors can be represented losslessly at those ratios. The dense materialization cost is a one-time build cost and is excluded from the inference apply measurements. Nonlinear end-to-end speedup includes the nonlinear input gate; kernel-only speedup is reported separately as `apply_speedup`. A follow-up correction changes `measured_speedup` to mean the end-to-end ratio, avoiding an ambiguity in the earlier JSON field.

### Next controller experiment

Pass36 adds an exact initial-neighbour-frontier count and reports the time required to measure it. The next policy experiment should test whether this geometric feature predicts the queue/scan winner more reliably than changed-source count. The measurement cost must be included in controller overhead, and the policy must be compared against both fixed queue and fixed scan engines. No production default is changed.


## Pass38/Pass39 — active selector and reuse experiments

The spatial campaign shows a clear geometric dependence: compact clustered changes keep the dependency frontier small and favour queue propagation, while dispersed changes expand a much larger frontier and approach or cross over to scan. The next selector candidate (Pass39) uses the initial one-hop frontier-to-source ratio in addition to a small-dirty-count rule. Its default research policy is queue when dirty_count <= 32 or frontier_per_source <= 4.5, otherwise scan. Every selected result is checked against the scan, queue and full recomputation references. The policy decision time and the selected engine time are reported separately; queue dependency-index construction is included in the selected path. This is an experimental heuristic, not a production default.

Pass38 measures the real batch boundary that the one-query benchmark could not answer. It compares repeated full recomputation with scan-delta and queue-delta after building the same baseline trajectory once per batch. Queue dependency-table setup is charged to the queue path. The matrix varies one versus four queries and low/medium/high dirty counts. Query mutation preparation is common to all methods and deliberately excluded; background and dependency setup are included. This will show whether reuse amortises the otherwise dominant background-build cost.

The unequal-dimensional GF(16) results in Pass37 are mathematical evidence for exact contraction of the generated shared-basis-plus-core family, not proof that an arbitrary model weight matrix is low-rank or can be losslessly reconstructed. Follow-up factory work will sweep rank, basis/core sizes, and an explicit INT4 residual correction before testing imported model weights.


## Pass38/Pass39 measured results — run 51719366891

The campaign completed **90/90 jobs successfully** and emitted 89 artifacts, including the aggregate report.

### Pass39 — frontier-aware queue/scan selection

The policy selected queue for all five clustered densities. For both even and random changes it selected queue at 8 and 32 dirty tiles, then scan at 64, 96 and 128. This agreed with the individually faster measured engine in 12 of the 15 cases. The largest positive recorded adaptive regret was about 1.13%; some measurements showed negative regret because the selected path happened to time faster than its separately measured engine baseline. The policy-decision measurement ranged from roughly 0.002 to 0.039 ms. All 15 outputs matched all reference paths exactly.

This is a promising first result, not a stable threshold: the 64-tile cases are near ties, the random 96-tile case narrowly favoured queue in its isolated timing, and one hosted-run campaign is not enough to establish a hardware-independent policy. Repeat runs and a second lattice size remain required.

### Pass38 — cost of reusing a background trajectory

The six 12^4 cases compare repeated full recomputation with scan/queue after one shared background build. Both paths include their setup costs; query mutation preparation is common and excluded.

| Queries sharing background | Changed tiles/query | Full recompute (ms) | Scan end-to-end (ms) | Queue end-to-end (ms) | Full / queue |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 427.4 | 438.3 | 436.6 | 0.979x |
| 1 | 32 | 427.2 | 457.2 | 455.7 | 0.937x |
| 1 | 96 | 427.5 | 506.3 | 505.9 | 0.845x |
| 4 | 8 | 1086.5 | 293.6 | 289.6 | 3.752x |
| 4 | 32 | 1314.5 | 420.7 | 415.1 | 3.167x |
| 4 | 96 | 1127.4 | 487.3 | 492.8 | 2.288x |

The one-query path is slower because background construction dominates. When four different inputs reuse the same background, total batch execution is 2.29–3.75x faster than four full recomputations in these cases. Queue dependency setup is included and was about 0.08–0.12 ms. Every result matched the full reference exactly. This identifies a plausible reuse workload, not a universal gain: persistent background validity and update semantics must be real in the target application.

### Pass40 — structured rank and sparse INT4 residual correction

The next 48-case lane sweeps four unequal-dimensional tensor families (2D–5D), ranks 1/2/4/8, and residual densities 0/1/5%. It generates a shared-basis-plus-core GF(16) operator and injects a deterministic sparse residual. Residual values are charged as 4-bit values and row/column coordinates are included in the storage estimate. Dense weights and outputs are compared exactly against factorized execution plus sparse residual correction.

This bounds the experiment to a structured-plus-sparse operator family. It does not claim arbitrary dense or imported language-model weights can be represented this way. Factor creation/materialization is reported separately from apply time; rank, residual density, coordinate overhead, storage ratio, arithmetic ratio and exactness are all recorded.


### Pass40 results — run 51720034362

The full campaign completed successfully: **48/48 rank/residual cases passed**, with exact weight reconstruction and exact dense-versus-factor-plus-residual output equality in every case. The enclosing Research Factory run completed successfully and produced its consolidated report.

The shape families were deliberately unequal and grew from 2D through 5D. Each case compared a dense GF(16) operator with a shared-basis/core factorisation plus a sparse 4-bit residual. The residual storage estimate includes both coordinate fields, not just the values.

| Outer family | Storage ratio range | Multiply/XOR operation ratio range | Apply speedup range |
|---:|---:|---:|---:|
| 2D | 1.70–20.57x | 2.28–20.57x | 0.61–2.41x |
| 3D | 2.77–72.0x | 6.21–72.0x | 2.12–11.74x |
| 4D | 3.10–230.4x | 11.8–230.4x | 3.54–79.76x |
| 5D | 2.89–921.6x | 17.04–921.6x | 4.24–424.69x |

The 2D family shows the crossover problem clearly: although factor-plus-residual storage remains smaller, residual scatter and Python/numpy dispatch can cost more than the tiny dense operation. The 3D–5D generated families were faster in every tested rank/density combination, including 5% residual density. The best 5D case was rank 1 with no residual (921.6x counted storage and 424.69x measured apply speedup); it is a deliberately favourable synthetic low-rank case, not an arbitrary dense weight result.

All apply timings use already constructed factors and residual coordinates. The benchmark reports base materialisation separately and excludes factor creation from the measured apply path. A real implementation must amortise factor construction over enough inference operations, and its actual device kernels must be measured. The result proves exactness and efficiency for this generated structured-plus-sparse GF(16) family only. It does **not** prove that arbitrary Hugging Face model weights have low rank or can be reconstructed with a sparse residual at these ratios.


## Pass41 — imported Hugging Face model weights

The next real-data gate uses the public HuggingFaceTB/SmolLM2-135M model, whose model card reports Apache-2.0 licensing and a 269 MB model.safetensors file. Its configuration declares 30 transformer layers, hidden size 576 and intermediate size 1536. The sampler resolves the model commit once, downloads only the single safetensors file, records its immutable revision and SHA-256, and extracts the three MLP projection matrices from layer 15.

Pass41 fans out 36 cases: gate_proj, up_proj, and down_proj; ranks 8/16/32/64; and residual densities 0/1/5%. This tests a real BF16 weight source with FP16 low-rank factors and signed INT4 residual values plus a scale. It is numerical approximate matrix arithmetic, not GF(16) field multiplication. The benchmark reports weight Frobenius error, output relative error/cosine similarity, maximum errors, storage including row/column coordinates and residual scale, operation estimates, factor-build cost and apply timing. It includes whether each case meets a configurable 1% output-error target.

Only one middle layer and its three MLP matrices are sampled in this first pass. Results cannot be generalized to every layer or the whole model until the follow-up layer sweep. Factor creation is excluded from apply timing and must be amortised in a real inference path.


## Pass41 — production batch acceptance gate

The real-model matrix is followed by an automatic production-candidate gate. It downloads the 36 projection/rank/residual result artifacts and selects at most one configuration per MLP projection. Initial acceptance criteria: output relative error <=1%, storage ratio >=1.0x, and measured apply speedup >=1.0x. The full 36-case sweep and successful model-sample job are required, and all three projections must each have a passing configuration.

If any requirement is missing, the report explicitly selects **dense fallback**. The gate emits a candidate manifest and report only; it does not deploy weights or modify production code. This avoids promoting a configuration merely because it has a high compression ratio while missing the quality target. The next step after the gate passes is to implement a native runtime for the selected configurations and validate full model outputs.


## Pass42 — imported-weight 4D Tucker cross-lattice

Pass41 established a negative result on real SmolLM2-135M layer-15 weights: all 36 tested 2D FP16 low-rank plus 0/1/5% signed-INT4 residual configurations missed the 1% output-relative-error target. Output errors were roughly 0.66–0.98. Storage and timing ratios at these settings do not constitute usable model acceleration.

Pass42 tests a two-sided 4D shared-basis representation rather than relaxing the accuracy requirement. The matrix is reshaped as [output_cell,input_cell,output_local,input_local]; shared output and input outer bases are extracted independently, and a local interaction core couples their latent coordinates. The measured path is input-basis projection, local-core interaction, and output-basis projection. A sparse signed-INT4 residual is included with all four coordinate widths and its scale charged to storage.

The first sweep covers all three imported MLP projections, four asymmetric/symmetric outer-rank pairs, and residual densities 0/1/5%: 36 cases. The gate requires <=1% output-relative error, >=1.0x coordinate-inclusive storage, and >=1.0x measured apply speedup for every projection. Every case is recorded; no configuration is deployed automatically. Dense fallback remains mandatory when no candidate qualifies.


## Pass43 — shared-local-basis cross-lattice real-weight projection

Pass43 adds a distinct representation for the imported SmolLM2-135M MLP matrices, separate from the existing Pass42 two-axis Tucker experiment. Each matrix is reshaped as output-cell × input-cell × local-output × local-input. A shared local-output basis and shared local-input basis are learned across all outer cells; each cell stores a small interaction core. A sparse signed-INT4 correction is applied to selected residual coordinates.

This is not the same as a single global low-rank factorisation. The outer cell grid remains explicit and each cell has its own interaction core, while the local bases are shared. The apply path performs input-local projection, outer-cell interaction, and output-local reconstruction. Residual coordinates and values are included in storage estimates. The implementation quantizes persisted shared bases and per-cell cores to FP16, then uses those quantized values in the reconstruction and timed FP32-accumulation path.

The Pass43 54-case batch sweeps three projections × two local block sizes (64, 96) × three ranks (4, 8, 16) × three residual densities (0%, 1%, 5%). It is compared alongside Pass41's 36-case global low-rank matrix. Pass42's 36-case Tucker sweep remains an independent experiment and has its own gate. A combined 90-case gate admits a candidate only if every MLP projection has at least one configuration with output relative error ≤1%, storage ratio ≥1×, and measured apply speedup ≥1×. If either sweep fails/incompletes, or any projection has no eligible candidate, the gate retains dense fallback.

Local unit tests pass for exact reconstruction of a synthetic matrix generated from shared local bases and per-cell cores, output agreement on that constructed family, residual-coordinate storage accounting, and invalid block-shape rejection. These tests validate the method's algebra and implementation; real SmolLM2 accuracy and hosted-runner performance remain to be measured. No final packed payload, native C++ kernel, deployment, or full-model inference path is produced by this stage.


## Pass44 — real layer-15 activation validation

Pass44 closes a scientific gap in the earlier Pass41–Pass43 weight sweeps. Their output-error probes used deterministic Gaussian vectors. Those are useful generic matrix probes, but they are not the activation distribution seen by the actual transformer layer.

The new CPU-only activation-capture job loads the same immutable SmolLM2-135M checkpoint revision recorded by the weight sampler, runs a fixed prompt set through the complete causal language model, and registers forward-pre-hooks on layer 15's `gate_proj`, `up_proj`, and `down_proj`. The three captured arrays therefore contain the actual inputs entering those projection modules, including the post-gating input entering `down_proj`. The capture manifest records checkpoint revision and file SHA256, prompt-set hash, token counts, runtime versions, tensor shapes, and an SHA256 of the compressed activation archive.

All Pass41, Pass42 and Pass43 analysis jobs now load and checksum-verify this activation archive against the sampled weight revision. Output error is measured over every captured token row. Runtime comparisons use the first 32 rows per projection, so each candidate's timing batch remains bounded and comparable. Gaussian mode remains available when running the scripts manually, but the production candidate gate explicitly rejects Gaussian-reference records. It also requires a successful activation-capture job and a single consistent activation archive hash across the matrix.

This validation is closer to actual layer use but is still a projection-level test: it does not yet compare the complete SiLU-gated MLP result or evaluate end-to-end language-model quality. The next acceptance step, after an activation-aware candidate exists, is full MLP output comparison and then native CPU inference with a dense fallback.


## Pass45 — high-rank shared-basis cross-lattice refinement

The activation-aware Pass44 run completed successfully and collected the full 90 baseline records. It confirmed that some low-rank configurations can improve storage or apply speed, but the observed real-input error remains far outside the 1% gate. The gate correctly retained dense fallback.

Pass45 extends the shared-local-basis sweep to ranks 24, 32 and 48, block sizes 64 and 96, and signed-INT4 residual densities 5% and 10%. It runs on the same pinned SmolLM2 layer-15 activation archive, using the same FP16-round-tripped shared bases and per-cell cores and charging residual coordinates and scale to storage. This is a 36-case targeted refinement, not a change to the acceptance standard.

The combined production gate now requires exactly 126 unique cases: 36 global-low-rank, 54 Pass43 shared-local-basis, and 36 Pass45 high-rank-refinement cases. It also requires successful real activation capture, matching activation hashes, and all three original numerical/storage/runtime thresholds. If Pass45 still fails, the evidence will point toward a different representation or a fuller block-local method rather than ever larger global/shared ranks.


## Pass46 — activation-conditioned input subspace with disjoint prompt holdout

Pass46 changes the approximation objective. Rather than asking a low-rank representation to reconstruct a whole weight matrix uniformly, it learns the right-hand input subspace from layer-15 activation rows produced by eight training prompts. The remaining four prompts are held out and never participate in basis construction.

For each projection weight matrix (W\in\mathbb{R}^{m\times n}), training activations (X_{train}\in\mathbb{R}^{s\times n}) produce a rank-(k) right singular basis (Q\in\mathbb{R}^{n\times k}). The stored representation is (Q\) and (B=WQ\), both rounded to FP16 before evaluation. The application is (Y\approx(XQ)B^T\). Error is evaluated over every training and holdout token, but the acceptance gate uses holdout error only. Timing uses a fixed batch of up to 32 holdout rows.

The activation loader verifies the immutable model revision, source-weight SHA256, compressed archive SHA256, array shapes, and non-overlapping prompt indices. The same archive hash is recorded in all result rows, so train and holdout arrays cannot silently come from a different checkpoint or prompt-capture run.

The Pass46 sweep covers three MLP projections and ranks 16, 32, 48, 64, 96 and 128: 18 cases. The combined candidate gate now requires exactly 144 unique results (36 Pass41 global low-rank + 54 Pass43 shared-local-basis + 36 Pass45 high-rank refinement + 18 Pass46 activation-conditioned subspace). Every selected projection must satisfy holdout output relative error ≤1%, storage ratio ≥1× and measured apply speedup ≥1×. The activation capture and all four numerical lanes must succeed; otherwise dense fallback remains mandatory.

Pass46 is a data-conditioned projection baseline, not yet the final MatrixFlow/FP4 hardware path. It identifies whether the real token-input distribution has a compact subspace worth encoding in a later packed lattice. The next step after a successful candidate is full SiLU-gated MLP output comparison, packed factor/residual serialization, native CPU execution and target-machine benchmarking. No deployment occurs in this experiment.


## Pass47 — activation-weighted output SVD

Pass46 selected input directions using the activation covariance alone. That minimizes activation reconstruction error, but does not necessarily prioritize directions that contribute most to the projection outputs. Pass47 changes the objective.

For each projection, it forms the training output matrix (Y_{train}=X_{train}W^T), takes its optimal rank-(k) truncated SVD (U_k\Sigma_kV_k^T), and solves (X_{train}A\approx U_k\Sigma_k). The candidate stores (A) and (V_k), with both factors rounded to FP16 before evaluation. Its inference path is (x\mapsto(xA)V_k^T). This is the optimal rank-(k) output approximation on training tokens (up to the least-squares numerical tolerance); the disjoint prompt holdout measures whether that approximation generalizes beyond calibration data.

The Pass47 sweep covers three MLP projections and ranks 32, 64, 96, 128, 160 and 192: 18 cases. The combined real-model gate now requires exactly 162 unique records across Pass41, Pass43, Pass45, Pass46 and Pass47, plus successful sampler and activation capture and a consistent pinned activation hash. Holdout output relative error must remain ≤1%, actual FP16 factor storage must save space, and measured apply speed must beat dense. If no method passes all requirements for every projection, dense fallback remains mandatory.

This experiment is more directly aligned with the target projection outputs than selecting high-variance input directions alone. It still measures projection-level outputs; full SiLU-gated MLP validation and native runtime execution remain subsequent acceptance stages.


## Pass48 — output-tiled activation-weighted SVD

Pass47 fits one activation-weighted factor pair for an entire projection. Pass48 partitions output channels into independent tiles; each tile computes its own training output SVD and its own least-squares input lift. This lets different output regions retain different input directions rather than sharing one global basis.

For each output tile (g), it forms (Y_g=X_{train}W_g^T), takes a rank-(k) truncated SVD, and solves (X_{train}A_g\approx U_{g,k}\Sigma_{g,k}). The tile stores (A_g) and (V_{g,k}), both FP16-rounded. Inference computes each tile's latent coordinates and reconstructs its output channels independently. This is a non-symmetric, output-partitioned structure and is a useful bridge toward MatrixFlow's per-cell/per-lattice computation.

Pass48 tests three projections × output tile sizes 64/128 × ranks 16/32/48: 18 cases. The final partial tile is zero-padded in the current runtime buffer, and storage and operation accounting charge the full padded shape. This deliberately avoids hiding padding overhead. Output error is measured on all disjoint holdout prompt tokens; selection also requires at least 1× serialized storage saving and 1× measured apply speedup.

The production candidate matrix now expects exactly 198 records across Pass41, Pass43, Pass45, Pass46, Pass47 and Pass48. Candidate readiness additionally requires successful completion of every lane and one shared immutable model/activation hash. Dense fallback remains the only outcome if any projection has no eligible candidate.


## Pass49 — balanced topic-group activation calibration

Pass48's 18-case output-tiled SVD sweep completed without a qualifying candidate. Best output-tiled holdout errors were approximately 32.65% for gate_proj, 45.19% for up_proj and 61.17% for down_proj. The best global Pass47 weighted-SVD cases remained better on all three projections (31.78%, 43.54% and 59.95% respectively), while several output-tile configurations were slower than dense application. The combined Pass48 gate completed all 180 unique records with no duplicates and correctly retained dense fallback.

Pass49 tests whether the earlier training/holdout gap is amplified by a small, sequentially split prompt corpus. It captures 40 prompts organized into eight technical domains: CPU microarchitecture, digital logic, linear algebra, neural networks, quantization/approximation, memory/parallel computing, accelerators/fabrics, and measurement/validation. Each domain contributes five prompts. The first four in every group are used for calibration and the fifth is held out, giving 32 training prompts and eight balanced, interleaved holdout prompts. The exact indices and group names are recorded in the activation manifest; the split is deterministic and disjoint.

A separate CPU full-model capture job uses the same pinned SmolLM2 checkpoint as the weight sampler. A distinct Pass49 weighted-output-SVD evaluator uses the existing truncated output-SVD plus least-squares input-lift method, but fits against the larger balanced training set and evaluates only on the eight held-out prompts. Ranks 64, 96, 128, 192, 256 and 320 are swept for all three MLP projections (18 cases). The activation archive is checksummed separately from the Pass44 12-prompt archive. The production gate now verifies one consistent activation hash per experiment, and for Pass49 requires exactly the interleaved 32/8 prompt index split.

The combined candidate matrix now expects exactly 198 unique cases (Pass41 36 + Pass43 54 + Pass45 36 + Pass46 18 + Pass47 18 + Pass48 18 + Pass49 18). Every projection must still meet holdout output relative error ≤1%, storage ratio ≥1× and measured apply speedup ≥1×. Both balanced-capture and balanced-SVD jobs must succeed. A larger calibration set is an experiment, not a relaxation of the acceptance standard.
