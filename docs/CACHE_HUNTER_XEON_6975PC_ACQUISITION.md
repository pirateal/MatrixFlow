# MatrixFlow exact Xeon 6975P-C cache acquisition

## Target

Acquire **20 simultaneously active GitHub-hosted runner VMs** which each report:

- CPU model containing the exact Intel model token `6975P-C`.
- Unique guest-visible L3 capacity exactly **480 MiB** (503,316,480 bytes).
- A distinct GitHub Actions runner identity.

The model token is deliberately exact: `6973P-C`, `8573C`, EPYC, and all other CPUs are misses even if they expose 480 MiB or more L3.

If 20 candidates qualify, their arithmetic aggregate is 9,600 MiB = 9.375 GiB of guest-visible L3. This sum is an inventory of per-VM cache reports, not one coherent shared cache.

## Previous sampling evidence

The preceding Cache Hunter runs observed four 6975P-C / 480 MiB candidates among 49 distinct candidate runner allocations (one in the 16-worker Cache Fabric cohort, one in the 12-candidate Cache Hunter cohort, and two in the 21-candidate sweep). That is an observed sample rate of about 8.2%, not a guaranteed allocation probability.

Under a simple independent-binomial model using 4/49 as the candidate hit rate, 512 candidate opportunities have an expected yield of about 41.8 matching machines. The probability of observing at least 20 is approximately 99.996% under that model. Actual GitHub runner allocation is not guaranteed to be independent or identically distributed, so the estimate is planning arithmetic only.

## Acquisition mechanism

Two independent workflows each define one 256-candidate matrix, the documented maximum matrix size per workflow run. Each uses Ubuntu 24.04, with at most 20 parallel candidate jobs.

- Batch A: 256 candidate IDs.
- Batch B: 256 candidate IDs.
- Combined candidate opportunities: 512.
- Per-workflow matrix cap: 256.
- Per-workflow max parallel: 20; GitHub's account-wide standard-runner concurrency remains the effective shared limit.
- No coordinator job is included during acquisition, because a coordinator would consume one of the scarce runner slots.
- A candidate measures its CPU model and unique L3 groups. A miss writes its report to the job log and exits promptly, releasing its runner.
- An exact match uploads a JSON artifact and holds that same runner for at most 2,700 seconds (45 minutes).
- Once 20 matching jobs are concurrently active, the other matrix jobs remain queued until slots are released. We verify the live set using GitHub's Actions Jobs API, artifact reports, distinct runner IDs, and overlapping job intervals.

The two workflow files have separate push path filters and no shared cancellation concurrency group, so starting Batch B cannot cancel Batch A's retained winners.

## Verification criteria

A successful acquisition requires all of the following at the same observation time:

1. At least 20 jobs are `in_progress`.
2. Every one of those jobs has a corresponding `xeon6975p-*-hit-*` artifact.
3. Every report confirms the exact `6975P-C` CPU token and 480 MiB unique visible L3.
4. The 20 jobs have 20 distinct GitHub runner names/IDs.
5. Their job intervals have a positive common overlap.

A completed or queued job is not an acquired active runner. Do not add sequentially sampled machines together and call them a simultaneous cache pool.

## Boundaries and caveats

These are ephemeral GitHub-hosted VMs. The hold is finite, the jobs time out, and the runner allocation is released at job completion. No persistent runner registration or concurrency-limit bypass is used.

The sysfs L3 inventory is guest-visible. Distinct GitHub runner IDs and identical 480 MiB cache reports do not prove physical-host independence, dedicated physical cache slices, or remote L3 accessibility. A subsequent phase must benchmark a cache-resident workload locally on every acquired VM, then evaluate data movement and MatrixFlow tile scheduling across workers.

GitHub documents a 256-job matrix limit per workflow run and a standard hosted-runner concurrency limit that varies by plan. The observed 20-job account-wide ceiling is consistent with the documented Free-plan standard-runner limit, but the exact subscription must not be inferred from this experiment alone.
