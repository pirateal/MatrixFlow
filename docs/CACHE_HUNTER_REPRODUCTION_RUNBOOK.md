# MatrixFlow 20 × Xeon 6975P-C — Reproduction Runbook

**Branch:** matrixflow-cache-hunter-v1  
**Verified achievement:** 20 simultaneously active GitHub-hosted runner VMs, each reporting Intel Xeon 6975P-C and exactly 480 MiB unique guest-visible L3.  
**Measured arithmetic total:** 9,600 MiB = 9.375 GiB of local L3 capacity across 20 runner VMs.

## What was achieved

On 2026-12-27, the acquisition produced:

- 20 matching candidate reports.
- 20 candidate jobs in progress at one observation.
- 20 distinct GitHub runner IDs.
- Exact CPU model token 6975P-C.
- Exactly 503,316,480 bytes (480 MiB) of deduplicated visible L3 per candidate.
- 9,600 MiB / 9.375 GiB aggregate arithmetic L3.

The selected cohort was composed of 7 matches from Batch A, 12 from Batch B, and one from the additional rolling acquisition workflow.

Results:
- [Batch A — run 52110738702](https://github.com/pirateal/MatrixFlow/actions/runs/52110738702)
- [Batch B — run 52110738581](https://github.com/pirateal/MatrixFlow/actions/runs/52110738581)
- [Additional acquisition — run 52110844804](https://github.com/pirateal/MatrixFlow/actions/runs/52110844804)
- [Full verified results table](CACHE_HUNTER_20_XEON_6975PC_RESULTS_2026-12-27.md)

## Repeat the acquisition

The workflows currently live on the feature branch, while the repository default branch is main. GitHub requires a workflow_dispatch definition to exist on the default branch before the Actions UI can manually dispatch it. Until the workflows are merged to main, use the branch-local push triggers below.

1. Open the [MatrixFlow Cache Hunter branch](https://github.com/pirateal/MatrixFlow/tree/matrixflow-cache-hunter-v1).
2. To launch Batch A and Batch B together, make a harmless run-note/comment update in experiments/xeon_6975p_hunter/acquire.py and commit it to this branch. Both A and B watch that shared source path, so the push starts both 256-candidate matrices.
3. Each batch has 256 candidate IDs and max-parallel 20, giving up to 512 candidate opportunities through the account's shared scheduling pool.
4. Let misses finish quickly. A candidate counts only when its report says the CPU model matches the 6975P-C token and unique visible L3 is exactly 480 MiB.
5. Exact matches upload an artifact and remain active for up to 45 minutes (2,700 seconds). Do not confuse a report from a completed job with a currently active machine.
6. If A/B are short of 20, a harmless run-note/comment update in experiments/cache_hunter_6975/acquire_6975.py triggers the additional 100-candidate rolling workflow. Its default target counter is scoped to its own workflow run, so a hit there is an additional live machine, but the C workflow does not automatically combine A/B artifacts into its internal target count. Its bounded wait is 15 minutes by default.
7. Verify the final cohort from the Actions Jobs API across all participating runs, not by reading one run's top-level state. Some run summaries can remain queued while part of their matrix has jobs in progress.

Once the workflows are merged to main, their workflow_dispatch inputs can be used from the Actions UI or GitHub CLI instead. Do not dispatch the same batches twice; each run can consume up to 20 shared runner slots.

### Exact verification rule

Count a target machine only when all these are true:

- A matching exact-hit artifact exists.
- Its candidate job is currently in progress.
- Its runner ID is present and unique across the selected set.
- The uploaded report says CPU 6975P-C, L3 bytes 503316480, and both match flags are true.

The 20-runner target is reached when there are 20 such rows and 20 unique runner IDs. The combined L3 arithmetic is then 20 × 480 MiB = 9,600 MiB = 9.375 GiB.

## Operational notes

- The account showed an effective 20-job concurrency boundary during these experiments. Other active workflows share that pool.
- Avoid running the llama.cpp RPC and other unrelated workflows during a repeat if you want all available slots focused on acquisition.
- The A/B exact-match candidate hold is 45 minutes. The extra rolling workflow has a 15-minute bounded wait by default.
- These are ephemeral GitHub-hosted VMs, not permanent machines. Jobs release their VM when they finish.
- Artifacts in the acquisition workflows are short-retention. Save the run IDs and download reports promptly.
- The total is the sum of each VM's visible local L3. It is not a single unified/coherent shared cache and does not prove the physical hosts are independent.

## Run the next benchmark cohort

Once the current acquisition cohort is released, update experiments/xeon6975pc_bench/REACQUIRE_BENCHMARK.md with a new run note and commit it to this branch. That marker push starts **MatrixFlow 6975P-C Local Cache and FP4 Benchmarks**.

The workflow searches up to 256 candidates with max-parallel 20. Exact matches run the native cache/FP4 suite, upload one benchmark JSON report per node, then remain active for a configurable hold window (default 600 seconds). A run-scoped artifact gate stops later candidates from probing after 20 exact-hit reports have been uploaded.

Workflow: [.github/workflows/matrixflow-6975pc-cache-bench.yml](../.github/workflows/matrixflow-6975pc-cache-bench.yml)  
Benchmark source: [cache_fp4_bench.cpp](../experiments/xeon6975pc_bench/cache_fp4_bench.cpp)

The default marker-triggered run is the full cache sweep. To run the workflow's reduced smoke-test mode or use the Run workflow button, first merge the workflow file to main; then it can be manually dispatched from Actions. Select quick only for a smoke test.
