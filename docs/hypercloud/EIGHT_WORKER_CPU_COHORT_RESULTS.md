# Hypercloud Eight-Worker CPU Cohort Qualification

Date: 2027-01-01  
Branch: `matrixflow-distributed-storage-model-cache-v1`  
`main` was not modified.

## Outcome

The corrected eight-worker qualification completed successfully on both x86-64 and ARM64 runner cohorts. Each cohort used four independent Ubuntu x86-64 runners and four independent Ubuntu ARM64 runners. All eight worker jobs completed, all reports were downloaded, integrity values agreed across workers, and the aggregate job emitted:

`HYPERCLOUD_EIGHT_WORKER_CPU_COHORT_PASS`

- Corrected run A: https://github.com/pirateal/MatrixFlow/actions/runs/53122616893
- Corrected run B: https://github.com/pirateal/MatrixFlow/actions/runs/53122650027
- Earlier failed attempt (all workers passed; aggregation had a schema-assumption bug): https://github.com/pirateal/MatrixFlow/actions/runs/53122498895

## Aggregate measurements

These are sums of per-runner throughput for independent identical workloads, not a single shared-memory benchmark. Runner allocation and CPU models can vary between runs.

| Workload | Run A aggregate | Run B aggregate |
|---|---:|---:|
| FP4 vector cells/s | 39,148,208.658 | 32,560,367.072 |
| INT32 GEMM ops/s | 253,360,719.909 | 205,481,127.052 |
| Mandelbrot pixels/s | 3,782,434.529 | 3,098,174.655 |
| SHA-256 MiB/s | 4,504.301 | 3,993.362 |
| Memory bytes/s | 291,130,334.617 | 246,779,161.691 |

The variation is a reminder that hosted-runner hardware is not guaranteed to be identical between cohorts. Preserve individual worker reports as the basis for architecture and per-runner comparisons; aggregate sums are a capacity snapshot, not a stable hardware specification.

## Workloads and validation

Each worker executes the same deterministic suite:

- FP4 vector addition over 65,536 cells.
- INT32 matrix multiplication (72×72).
- Mandelbrot rendering (320×320, 100 iterations).
- SHA-256 over a 64 MiB input.
- Three passes over a 32 MiB memory working set.

The aggregator verifies eight unique worker IDs, the expected report schema, and matching non-empty integrity values for every workload. It accepts the workload's declared `sha256` or `checksum` field rather than assuming every workload uses the same field name.

## Important scope boundary

This qualification measures eight independent runner CPUs executing deterministic workloads concurrently. It does **not** yet prove that Hypercloud's HardwarePool scheduler distributes one workload across eight workers, nor does it measure scale-up efficiency for a common task, sustained inter-worker bandwidth, or distributed storage persistence after an entire runner cohort disappears.

Those remain separate integration qualifications. The separate eight-worker pool/storage swarm has already passed authenticated worker registration, active/standby promotion after worker loss, FP4 task retry/completion, replicated object storage, and SHA-verified retrieval from a non-primary replica:

https://github.com/pirateal/MatrixFlow/actions/runs/53122252066

## Reproduction

Run the workflow `MatrixFlow Hypercloud CPU Cohort Qualification (corrected)` on this branch, or use the workflow-dispatch control in GitHub Actions. Reports are retained as workflow artifacts for 30 days.

Do not interpret this runner cohort as a permanent Hypercloud deployment. Hosted runner filesystems are ephemeral, and the external durable object archive still requires a configured and verified bucket.
